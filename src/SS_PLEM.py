"""
Módulo de optimización (PLEM / MILP) para el Shelf Selection.

Resuelve, mediante programación lineal entera mixta con PuLP + CBC,
la selección de órdenes y su asignación a ubicaciones (rack, cara)
para un ciclo del Task Manager.
"""

import time

import pulp as lp


def solver(
    N,
    R,
    C_Rack,
    O,
    ord_a_procesar,
    ord_a_vencerse,
    ubicaciones_por_articulo,
    tareas_pend=None,
    t_0=None,
    F=("Cara_1", "Cara_2", "Cara_3", "Cara_4"),
    Wc=2,
    Wm=1,
    WSLA=25,
    LIMITE_TIEMPO_SEG=300,
    GAP_RELATIVO=0.02,
):
    """
    Resuelve el modelo PLEM sobre el subconjunto de órdenes candidatas.

    Parámetros
    ----------
    N : int
        Cantidad objetivo de órdenes a procesar en el ciclo (incluye las
        tareas pendientes obligatorias). En la práctica se recibe ya ajustado
        como max(N_original, cantidad_tareas_pendientes).
    R : pandas.Series
        Stock agregado por (Rack, Cara, Inventory ID).
    C_Rack : dict
        Costo de utilización por rack: 5 (frío) o 3 (tibio).
    O : dict
        Órdenes disponibles: {order_id: {'item_id': ..., 'cantidad': ...}}.
    ord_a_procesar : iterable
        Órdenes candidatas que pasan al solver.
    ord_a_vencerse : iterable
        Órdenes próximas a vencer (conjunto O_v).
    ubicaciones_por_articulo : dict
        {item_id: [(rack, cara), ...]} con las ubicaciones posibles del ítem.
    tareas_pend : dict, opcional
        {(rack, cara): [order_id, ...]} con asignaciones obligatorias.
    t_0 : float, opcional
        Timestamp de inicio del ciclo (para descontar el tiempo ya consumido).
    F : tuple
        Caras de cada rack.
    Wc, Wm, WSLA : float
        Ponderadores de la función objetivo.
    LIMITE_TIEMPO_SEG : float
        Presupuesto total del ciclo en segundos (por defecto 300 s = 5 min).
    GAP_RELATIVO : float
        Gap relativo aceptado por CBC respecto del óptimo (por defecto 2 %).

    Devuelve
    --------
    tuple
        (resultado, asignaciones, racks_utilizados, ordenes_por_cara)
    """
    if t_0 is None:
        t_0 = time.time()
    tareas_pend = tareas_pend or {}

    # =========================================================================
    # Modelo implementado en PuLP
    # =========================================================================
    prob = lp.LpProblem("Minimizar_seleccion_racks", lp.LpMinimize)

    racks_ids = R.index.get_level_values("Rack").unique().tolist()
    racks_set = set(racks_ids)
    faces_ids = list(F)

    # --- Variables de decisión ---
    x = {}
    x_por_orden = {o_id: [] for o_id in ord_a_procesar}
    x_por_cara = {(r, f): [] for r in racks_ids for f in faces_ids}

    for o_id in ord_a_procesar:
        item_id = O[o_id]["item_id"]
        for r, f in ubicaciones_por_articulo.get(item_id, []):
            if r in racks_set and f in faces_ids:
                var = lp.LpVariable(f"x_({o_id},{r},{f})", cat="Binary")
                x[(o_id, r, f)] = var
                x_por_orden[o_id].append(var)
                x_por_cara[(r, f)].append(var)

    y = lp.LpVariable.dicts("y", racks_ids, cat="Binary")
    z = lp.LpVariable.dicts("z", (racks_ids, faces_ids), cat="Binary")
    s = lp.LpVariable.dicts("s", list(ord_a_vencerse), cat="Binary")

    # --- Función objetivo ---
    costo_caras = Wc * lp.lpSum(
        z[r][f] for r in racks_ids for f in faces_ids
    )
    costo_racks = Wm * lp.lpSum(C_Rack[r] * y[r] for r in racks_ids)
    costo_sla = WSLA * lp.lpSum(s[o] for o in ord_a_vencerse)

    prob += costo_caras + costo_racks + costo_sla, "Costo_Total"

    # --- Restricciones ---

    # 1. Cobertura: cada orden se asigna como máximo a una ubicación.
    for o_id in ord_a_procesar:
        prob += lp.lpSum(x_por_orden[o_id]) <= 1

    # 2. Tareas pendientes obligatorias.
    for (r, f), lista_ordenes in tareas_pend.items():
        for o_id in lista_ordenes:
            if (o_id, r, f) in x:
                prob += x[(o_id, r, f)] == 1

    # 3. Disponibilidad de stock por (rack, cara, item).
    ordenes_por_ubicacion = {}
    for (o_id, r, f) in x:
        ordenes_por_ubicacion.setdefault((r, f), []).append(o_id)

    for (r, f), ordenes_en_ubicacion in ordenes_por_ubicacion.items():
        ordenes_por_item = {}
        for o_id in ordenes_en_ubicacion:
            item_id = O[o_id]["item_id"]
            ordenes_por_item.setdefault(item_id, []).append(o_id)

        for item_id, ordenes_del_item in ordenes_por_item.items():
            demanda_item = lp.lpSum(
                x[(o_id, r, f)] * O[o_id]["cantidad"]
                for o_id in ordenes_del_item
            )
            stock_item = R.get((r, f, item_id), 0)
            prob += demanda_item <= stock_item

    # 4. Total de órdenes satisfechas: al menos min(|O|, N).
    ordenes_con_ubicacion = sum(
        1 for o_id in ord_a_procesar if x_por_orden[o_id]
    )
    target_ordenes = min(ordenes_con_ubicacion, N)
    if target_ordenes > 0:
        prob += lp.lpSum(x.values()) >= target_ordenes

    # 5. Relación vencimiento-asignación.
    for o_id in ord_a_vencerse:
        prob += s[o_id] >= 1 - lp.lpSum(x_por_orden[o_id])

    # 6. Relación cara-asignación (x -> z).
    big_m = max(1, ordenes_con_ubicacion)
    for r in racks_ids:
        for f in faces_ids:
            suma_x_por_cara = lp.lpSum(x_por_cara[(r, f)])
            prob += big_m * z[r][f] >= suma_x_por_cara
            prob += z[r][f] <= suma_x_por_cara

    # 7. Relación rack-cara (z -> y).
    for r in racks_ids:
        suma_z_por_rack = lp.lpSum(z[r][f] for f in faces_ids)
        prob += len(faces_ids) * y[r] >= suma_z_por_rack
        prob += y[r] <= suma_z_por_rack

    # =========================================================================
    # Solución y salida
    # =========================================================================
    delta = time.time() - t_0
    tiempo_disponible = max(1.0, LIMITE_TIEMPO_SEG - delta)
    solver_con_limite = lp.PULP_CBC_CMD(
        timeLimit=tiempo_disponible,
        msg=False,
        gapRel=GAP_RELATIVO,
    )

    start_time = time.time()
    prob.solve(solver_con_limite)
    end_time = time.time()

    estado = lp.LpStatus[prob.status]

    asignaciones = []
    racks_utilizados = []
    ordenes_no_satisfechas_vencidas = 0
    ordenes_por_cara = {}

    if estado in ("Optimal", "Feasible"):
        for (o, r, f), var in x.items():
            if var.varValue is not None and var.varValue > 0.5:
                asignaciones.append((o, r, f))
                ordenes_por_cara.setdefault((r, f), []).append(o)

        for r in racks_ids:
            if y[r].varValue is not None and y[r].varValue > 0.5:
                racks_utilizados.append(r)

        for o_id in ord_a_vencerse:
            if s[o_id].varValue is not None and s[o_id].varValue > 0.5:
                ordenes_no_satisfechas_vencidas += 1

    resultado = {
        "estado": estado,
        "valor_objetivo": lp.value(prob.objective) if prob.objective else None,
        "tiempo_ejecucion_seg": round(end_time - start_time, 4),
        "num_variables": len(prob.variables()),
        "num_restricciones": len(prob.constraints),
        "ordenes_penalizadas_sla": ordenes_no_satisfechas_vencidas,
    }

    print(resultado)
    return resultado, asignaciones, racks_utilizados, ordenes_por_cara


def main():
    pass


if __name__ == "__main__":
    main()
