"""
Shelf Selection (SS) para un sistema robótico Goods-to-Person (G2P).

Incluye la lógica de un ciclo del módulo SS (gestión de vencimientos,
validación de tareas y stock, heurística de scoring y llamado al solver
PLEM) y una simulación de un día completo en lotes de 5 minutos a partir
de los archivos de data/.
"""

import random
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pandas as pd

from SS_PLEM import solver

# =============================================================================
# Rutas y configuración
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

ARCHIVO_ORDENES = DATA_DIR / "backlog_ordenes.csv"
ARCHIVO_STOCK = DATA_DIR / "stock_plano.csv"
ARCHIVO_LOG = RESULTS_DIR / "log_simulacion.csv"

# Límites temporales del ciclo
LIMITE_35_MIN = timedelta(minutes=35)  # menos de esto se considera vencida
LIMITE_40_MIN = timedelta(minutes=40)  # hasta esto se considera próxima a vencer
LIMITE_CICLO_SEG = 300                 # duración máxima del ciclo (5 minutos)
GAP_SOLVER = 0.02                      # gap relativo aceptado (2 %)

# Ponderadores de la función objetivo del PLEM
W_CARA = 2
W_RACK = 1
W_SLA = 25

# Costos de racks
COSTO_RACK_FRIO = 5
COSTO_RACK_TIBIO = 3
FRACCION_RACKS_TIBIOS = 0.20  # hasta 20 % de los racks pueden ser tibios

# Heurística de scoring / filtrado de candidatas
S_URGENCIA = 1.0
S_COSTO_RACK = 1.2
S_POPULARIDAD = 1.5
K_FACTOR = 1.8  # se conservan hasta 1.8 * N candidatas


def shelf_selection(
    dict_vencimientos,
    R,
    costos_racks,
    O,
    N,
    timestamp_lote,
    LIMITE_35_MIN,
    LIMITE_40_MIN,
    ubicaciones_por_articulo,
    stock_max_por_item,
    tareas_pend=None,
):
    """
    Prepara los datos, gestiona vencimientos y llama al solver PLEM para la
    selección de racks y órdenes de un ciclo.

    Parámetros
    ----------
    dict_vencimientos : dict
        {due_date: set(order_id)} con los vencimientos del backlog.
    R : pandas.Series
        Stock disponible por (Rack, Cara, Inventory ID).
    costos_racks : dict
        Costo de utilizar cada rack (5 frío / 3 tibio).
    O : dict
        Órdenes pendientes: {order_id: {'item_id': ..., 'cantidad': ...}}.
    N : int
        Número de órdenes a procesar en el ciclo.
    timestamp_lote : datetime
        Timestamp del lote actual.
    LIMITE_35_MIN : timedelta
        Umbral para considerar una orden vencida.
    LIMITE_40_MIN : timedelta
        Umbral para considerar una orden próxima a vencer.
    ubicaciones_por_articulo : dict
        {item_id: [(rack, cara), ...]}.
    stock_max_por_item : pandas.Series
        Stock máximo de cada ítem en una ubicación.
    tareas_pend : dict, opcional
        {(rack, cara): [order_id, ...]} tareas obligatorias del ciclo.

    Devuelve
    --------
    tuple
        (resultados, asignaciones, racks_utilizados,
         ordenes_vencidas_en_ciclo, cantidad_ordenes_no_validas,
         ordenes_por_cara)
    """
    t_0 = time.time()
    tareas_pend = tareas_pend or {}

    # --- 1. Gestión de vencimientos ---
    ord_a_vencerse = set()
    ordenes_vencidas_en_ciclo = 0

    for venc in sorted(dict_vencimientos.keys()):
        tiempo_restante = venc - timestamp_lote

        if tiempo_restante < LIMITE_35_MIN:
            ordenes_vencidas_en_ciclo += len(dict_vencimientos[venc])
            for orden_id in dict_vencimientos[venc]:
                O.pop(orden_id, None)
            del dict_vencimientos[venc]
        elif tiempo_restante <= LIMITE_40_MIN:
            ord_a_vencerse.update(dict_vencimientos[venc])
        else:
            break

    # --- 2. Validación de tareas pendientes ---
    tareas_pend_validadas = {}
    for (r, f), lista_ordenes in tareas_pend.items():
        ordenes_validas_en_tarea = []
        for o_id in lista_ordenes:
            if o_id in O:
                item_id = O[o_id]["item_id"]
                cantidad = O[o_id]["cantidad"]
                if R.get((r, f, item_id), 0) >= cantidad:
                    ordenes_validas_en_tarea.append(o_id)
        if ordenes_validas_en_tarea:
            tareas_pend_validadas[(r, f)] = ordenes_validas_en_tarea

    ordenes_obligatorias = set()
    for lista_ordenes in tareas_pend_validadas.values():
        ordenes_obligatorias.update(lista_ordenes)

    # --- 3. Validación de stock y conjunto candidato ---
    ordenes_validas = set()
    for o_id, details in O.items():
        item_id = details["item_id"]
        cantidad_requerida = details["cantidad"]
        if stock_max_por_item.get(item_id, 0) >= cantidad_requerida:
            ordenes_validas.add(o_id)

    ord_a_procesar = ordenes_validas.union(ordenes_obligatorias)
    cantidad_ordenes_no_validas = len(set(O.keys()) - ord_a_procesar)

    # N nunca puede ser menor que la cantidad de tareas obligatorias.
    N_ajustado = max(N, len(ordenes_obligatorias))

    # --- 4. Heurística de puntuación (scoring) ---
    ord_a_procesar_final = ord_a_procesar

    if ord_a_procesar and len(ord_a_procesar) > (N_ajustado * K_FACTOR):
        print(
            f"\n>>> Aplicando heurística de puntuación sobre "
            f"{len(ord_a_procesar)} órdenes válidas..."
        )

        # Popularidad de cada ubicación: en cuántas órdenes candidatas aparece.
        popularidad_ubicaciones = Counter()
        items_a_procesar = {
            o_id: O[o_id]["item_id"] for o_id in ord_a_procesar
        }
        for item_id in items_a_procesar.values():
            for ubicacion in ubicaciones_por_articulo.get(item_id, []):
                popularidad_ubicaciones[ubicacion] += 1

        # Score de popularidad promedio por orden (luego se normaliza).
        scores_popularidad_brutos = {}
        for o_id in ord_a_procesar:
            item_id = items_a_procesar[o_id]
            ubicaciones = ubicaciones_por_articulo.get(item_id, [])
            if not ubicaciones:
                scores_popularidad_brutos[o_id] = 0
                continue
            scores_popularidad_brutos[o_id] = sum(
                popularidad_ubicaciones.get(u, 0) for u in ubicaciones
            ) / len(ubicaciones)

        max_score_pop = (
            max(scores_popularidad_brutos.values())
            if scores_popularidad_brutos
            else 0
        )
        scores_popularidad_normalizados = {
            o_id: (score / max_score_pop if max_score_pop > 0 else 0)
            for o_id, score in scores_popularidad_brutos.items()
        }

        # Cálculo del puntaje final por orden.
        puntajes = {}
        for o_id in ord_a_procesar:
            item_id = items_a_procesar[o_id]

            # Urgencia: 1 si la orden está próxima a vencer.
            score_urgencia = 1.0 if o_id in ord_a_vencerse else 0.0

            # Costo de rack: prioriza ubicaciones de menor costo.
            ubicaciones = ubicaciones_por_articulo.get(item_id, [])
            min_costo = COSTO_RACK_FRIO
            if ubicaciones:
                min_costo = min(
                    costos_racks.get(r, COSTO_RACK_FRIO) for r, f in ubicaciones
                )
            score_costo_rack = 1 / min_costo if min_costo > 0 else 0

            score_popularidad = scores_popularidad_normalizados.get(o_id, 0)

            puntajes[o_id] = (
                S_URGENCIA * score_urgencia
                + S_COSTO_RACK * score_costo_rack
                + S_POPULARIDAD * score_popularidad
            )

        # Filtrado: top K = 1.8 * N + tareas obligatorias.
        ordenes_ordenadas = sorted(
            puntajes.keys(), key=lambda o: puntajes[o], reverse=True
        )
        K = min(len(ordenes_ordenadas), int(N_ajustado * K_FACTOR))
        ord_a_procesar_filtradas = set(ordenes_ordenadas[:K])
        ord_a_procesar_final = ord_a_procesar_filtradas.union(
            ordenes_obligatorias
        )

        print(
            f">>> Heurística aplicada: {len(ord_a_procesar_final)} "
            f"candidatas seleccionadas para el solver."
        )

    ord_a_vencerse_final = [
        o_id for o_id in ord_a_vencerse if o_id in ord_a_procesar_final
    ]

    # =========================================================================
    # Llamada al solver PLEM
    # =========================================================================
    if not ord_a_procesar_final:
        resultados = {
            "estado": "No_ordenes_para_procesar",
            "valor_objetivo": 0,
            "tiempo_ejecucion_seg": 0,
            "num_variables": 0,
            "num_restricciones": 0,
            "ordenes_penalizadas_sla": 0,
        }
        asignaciones = []
        racks_utilizados = []
        ordenes_por_cara = {}
    else:
        resultados, asignaciones, racks_utilizados, ordenes_por_cara = solver(
            N_ajustado,
            R,
            costos_racks,
            O,
            ord_a_procesar_final,
            ord_a_vencerse_final,
            ubicaciones_por_articulo,
            tareas_pend=tareas_pend_validadas,
            t_0=t_0,
            Wc=W_CARA,
            Wm=W_RACK,
            WSLA=W_SLA,
            LIMITE_TIEMPO_SEG=LIMITE_CICLO_SEG,
            GAP_RELATIVO=GAP_SOLVER,
        )

    return (
        resultados,
        asignaciones,
        racks_utilizados,
        ordenes_vencidas_en_ciclo,
        cantidad_ordenes_no_validas,
        ordenes_por_cara,
    )


def main():
    """Simulación del algoritmo Shelf Selection sobre un día completo."""
    random.seed(12)

    try:
        df_ordenes = pd.read_csv(ARCHIVO_ORDENES)
        df_ordenes["creation_date"] = pd.to_datetime(
            df_ordenes["creation_date"]
        )
        df_ordenes["due_date"] = pd.to_datetime(df_ordenes["due_date"])
        df_racks_raw = pd.read_csv(ARCHIVO_STOCK)
    except FileNotFoundError as e:
        print(f"Error: archivo no encontrado - {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error al leer archivos CSV: {e}")
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    costos_racks = {
        r: COSTO_RACK_FRIO for r in df_racks_raw["Rack"].unique()
    }
    df_racks = df_racks_raw.groupby(
        ["Rack", "Cara", "Inventory ID"]
    )["Cantidad"].sum()
    total_racks = len(df_racks.index.get_level_values("Rack").unique())
    LIMITE_RACKS_TIBIOS = int(total_racks * FRACCION_RACKS_TIBIOS)

    dict_vencimientos = {}
    O = {}
    racks_tibios = set()
    log_simulacion = []

    grupos_por_tiempo = df_ordenes.groupby(
        pd.Grouper(key="creation_date", freq="5min")
    )

    for timestamp_lote, lote_df in grupos_por_tiempo:
        if lote_df.empty:
            continue

        print(f"\nProcesando lote {timestamp_lote}...")

        ordenes_ingresadas = len(lote_df)
        for orden in lote_df.itertuples():
            O[orden.order_id] = {
                "item_id": orden.item_id,
                "cantidad": orden.quantity,
            }
            dict_vencimientos.setdefault(orden.due_date, set()).add(
                orden.order_id
            )

        backlog_inicio = len(O)

        # --- Estructuras de datos auxiliares ---
        ubicaciones_por_articulo = {}
        for rack, face, item in df_racks.index:
            ubicaciones_por_articulo.setdefault(item, []).append((rack, face))

        stock_max_por_item = df_racks.groupby(level="Inventory ID").max()

        # --- Parámetros aleatorios del ciclo ---
        N = random.randint(1000, 2000)

        tareas_pend = {}
        if O:
            num_tareas_a_generar = random.randint(0, 100)
            ordenes_disponibles_para_tareas = list(O.keys())

            for _ in range(num_tareas_a_generar):
                if not ordenes_disponibles_para_tareas:
                    break
                orden_aleatoria = random.choice(
                    ordenes_disponibles_para_tareas
                )
                item_requerido = O[orden_aleatoria]["item_id"]

                if item_requerido in ubicaciones_por_articulo:
                    ubicacion_aleatoria = random.choice(
                        ubicaciones_por_articulo[item_requerido]
                    )
                    tareas_pend.setdefault(ubicacion_aleatoria, []).append(
                        orden_aleatoria
                    )
                    ordenes_disponibles_para_tareas.remove(orden_aleatoria)

        t_inicial = time.time()
        (
            resultados,
            asignaciones,
            racks_utilizados,
            vencidas_ciclo,
            ordenes_no_validas,
            ordenes_por_cara,
        ) = shelf_selection(
            dict_vencimientos,
            df_racks,
            costos_racks,
            O,
            N,
            timestamp_lote,
            LIMITE_35_MIN,
            LIMITE_40_MIN,
            ubicaciones_por_articulo,
            stock_max_por_item,
            tareas_pend=tareas_pend,
        )
        t_final = time.time()

        # --- Actualización de stock y backlog ---
        if asignaciones:
            ordenes_procesadas_ids = {asig[0] for asig in asignaciones}
            for orden_id, rack, cara in asignaciones:
                if orden_id in O:
                    item_id = O[orden_id]["item_id"]
                    cantidad = O[orden_id]["cantidad"]
                    stock_index = (rack, cara, item_id)
                    if stock_index in df_racks.index:
                        df_racks.loc[stock_index] -= cantidad
                        if df_racks.loc[stock_index] <= 0:
                            df_racks = df_racks.drop(stock_index)
                    else:
                        print(
                            "Alerta: el solver asignó stock de una ubicación "
                            f"inexistente: {stock_index}"
                        )

            for orden_id in ordenes_procesadas_ids:
                O.pop(orden_id, None)
            for due_date in list(dict_vencimientos.keys()):
                dict_vencimientos[due_date].difference_update(
                    ordenes_procesadas_ids
                )
                if not dict_vencimientos[due_date]:
                    del dict_vencimientos[due_date]

        # --- Actualización de costos de racks (frío / tibio) ---
        racks_tibios.update(racks_utilizados)
        if len(racks_tibios) > LIMITE_RACKS_TIBIOS:
            racks_tibios = set(
                random.sample(sorted(racks_tibios), LIMITE_RACKS_TIBIOS)
            )
        for r_id in costos_racks:
            costos_racks[r_id] = (
                COSTO_RACK_TIBIO if r_id in racks_tibios else COSTO_RACK_FRIO
            )

        # --- Métricas del ciclo ---
        caras_utilizadas = len({(r, f) for _, r, f in asignaciones})
        costo_movimientos_racks = sum(
            costos_racks[r] for r in racks_utilizados
        )
        racks_tibios_utilizados = sum(
            1 for r in racks_utilizados if costos_racks.get(r) == COSTO_RACK_TIBIO
        )

        log_ciclo = {
            "timestamp": timestamp_lote,
            "N_ciclo": N,
            "tareas_pendientes_generadas": sum(
                len(v) for v in tareas_pend.values()
            ),
            "ordenes_ingresadas": ordenes_ingresadas,
            "ordenes_en_backlog_inicio": backlog_inicio,
            "ordenes_vencidas_ciclo": vencidas_ciclo,
            "ordenes_no_validas_stock": ordenes_no_validas,
            "ordenes_asignadas": len(asignaciones),
            "racks_utilizados": len(racks_utilizados),
            "caras_utilizadas": caras_utilizadas,
            "costo_movimientos_racks": costo_movimientos_racks,
            "racks_tibios_utilizados": racks_tibios_utilizados,
            "tiempo_ss": round(t_final - t_inicial, 4),
        }
        log_ciclo.update(resultados)
        log_simulacion.append(log_ciclo)

    if log_simulacion:
        df_log = pd.DataFrame(log_simulacion)
        df_log.sort_values(by="timestamp", inplace=True)
        df_log.reset_index(drop=True, inplace=True)
        df_log.to_csv(ARCHIVO_LOG, index=False)
        print(f"\nSimulación completada. Log guardado en {ARCHIVO_LOG}")
        print(
            f"Ciclos: {len(df_log)} | "
            f"órdenes asignadas: {int(df_log['ordenes_asignadas'].sum())} | "
            f"tiempo medio SS: {df_log['tiempo_ss'].mean():.2f} s"
        )


if __name__ == "__main__":
    main()
