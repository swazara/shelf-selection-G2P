# Shelf Selection en un sistema robótico G2P

Trabajo Práctico Final de **Optimización Aplicada a la Distribución Logística**.

Implementación en Python del módulo **Shelf Selection (SS)** para un almacén robótico **Goods-to-Person (G2P)**: cada 5 minutos se seleccionan órdenes del backlog y se asignan a ubicaciones `(rack, cara)` minimizando el costo de movimiento de racks, reduciendo las caras utilizadas (maximizando el PPF) y penalizando el incumplimiento de SLA.

El problema se formula como un **PLEM/MILP**. Dado que la instancia completa (~660.000 variables binarias) es inviable para resolución exacta en el límite operativo, el algoritmo combina:

- una **heurística de scoring** para filtrar órdenes candidatas (urgencia, costo de rack y popularidad), y
- un **solver MILP** (PuLP + CBC) sobre el subconjunto filtrado, con límite de tiempo y gap relativo del 2%.

## Estructura del repositorio

```
Shelf-Selection-G2P/
├── data/
│   ├── backlog_ordenes.csv   # backlog de órdenes (día simulado)
│   └── stock_plano.csv       # stock por rack, cara e ítem
├── docs/
│   ├── informe.pdf           # informe final
│   ├── informe.tex           # fuente LaTeX del informe
│   └── figures/              # figuras del informe
├── results/                  # se genera log_simulacion.csv al ejecutar
├── src/
│   ├── algoritmo_SS.py       # lógica del ciclo SS + simulación diaria
│   └── SS_PLEM.py            # modelo MILP en PuLP/CBC
├── .gitignore
└── README.md
```

## Requisitos

- Python 3.10+
- Dependencias: `pandas` y `pulp` (CBC se instala con PuLP)

## Ejecución

Desde la raíz del repositorio:

```bash
python src/algoritmo_SS.py
```

El script simula un día completo en lotes de 5 minutos con semilla fija (`random.seed(12)`), imprime el progreso por ciclo y genera:

```
results/log_simulacion.csv
```

El log incluye por ciclo: órdenes ingresadas, backlog al inicio, órdenes vencidas, no válidas por stock, asignadas, racks y caras utilizadas, costo de movimientos, racks tibios utilizados, tiempos, estado del solver y penalizaciones SLA.

## Modelo y reglas implementadas

- **Objetivo:** `min Wc·Σz + Wm·ΣC[r]·y + WSLA·Σs`, con `Wc=2`, `Wm=1`, `WSLA=25`.
- **Costos de rack:** frío `5`; tibio `3` para hasta el 20 % de los racks (los reutilizados en ciclos previos).
- **Vencimientos:** las órdenes con menos de 35 minutos restantes se consideran vencidas; las que vencen entre 35 y 40 minutos se marcan como urgentes (`O_v`).
- **Scoring heurístico** (se aplica cuando hay más de `1.8·N_eff` candidatas):
  `Score = 1.0·urgencia + 1.2·costo_rack + 1.5·popularidad`
  con `N_eff = max(N, |P|)`, conservando `K = ⌊1.8·N_eff⌋` órdenes más las tareas pendientes obligatorias.
- **Meta de órdenes:** al menos `min(|O_candidatas|, N_eff)` órdenes satisfechas.
- **Solver:** CBC con límite de 300 s por ciclo (descontando el preprocesamiento) y `gapRel = 0.02`.

## Datos de entrada

- `data/backlog_ordenes.csv`: `order_id, item_id, quantity, creation_date, due_date`
- `data/stock_plano.csv`: `Rack, Cara, Inventory ID, Cantidad, Nivel, Posicion`

Los archivos corresponden a los datos derivados utilizados por la simulación. El informe completo, con la formulación, el análisis exploratorio y las métricas de evaluación, está en [`docs/informe.pdf`](docs/informe.pdf).

## Autores

- Santiago Wilders Azara
- Manuel Matías Drescher
- Jorge Hernan Beron
- Alina Chocron
