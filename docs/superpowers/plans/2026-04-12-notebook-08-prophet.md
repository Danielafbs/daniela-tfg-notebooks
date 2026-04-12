# Notebook 08 Prophet Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/08_prophet.ipynb` para evaluar `Facebook Prophet` en los tres targets del TFG, con separación por estrategia `directa` y `residual`, métricas comparables con los baselines y persistencia reproducible en SQLite.

**Architecture:** El notebook 08 leerá contractualmente el bundle previo del notebook 07 para mantener el encadenamiento metodológico, reutilizará `dataset_final_modelado` del notebook 05 para el ajuste temporal y tomará `baselines_reference_bundle` del notebook 06 como referencia explícita de comparación. Prophet se implementará en una versión mínima y académica, con regresores exógenos pequeños y defendibles por target, manteniendo reconstrucción a escala absoluta en la estrategia residual.

**Tech Stack:** Python 3.12, Jupyter, SQLite, matplotlib, prophet, pandas y utilidades compartidas en `notebooks/utils.py`.

---

### Task 1: Fijar el contrato del notebook 08 con un red test mínimo

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/08_prophet.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/docs/superpowers/plans/2026-04-12-notebook-08-prophet.md`

- [ ] **Step 1: Escribir una comprobación roja**

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/08_prophet.ipynb')
assert nb.exists(), 'Falta 08_prophet.ipynb'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
try:
    row = conn.execute(
        """
        select 1
        from notebook_artifacts
        where notebook_key='08_prophet'
          and artifact_name='modelos_prophet_bundle'
        """
    ).fetchone()
except sqlite3.OperationalError as exc:
    raise AssertionError(f'Rojo valido: esquema o artifact ausente ({exc})')
assert row is not None, 'Falta el artifact modelos_prophet_bundle'
PY
```

- [ ] **Step 2: Ejecutar la comprobación y verificar que falla**

Run: el bloque anterior.  
Expected: `AssertionError` por notebook o artifact inexistente.

### Task 2: Implementar el notebook 08 y su loader compartido

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/08_prophet.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/utils.py`

- [ ] **Step 1: Añadir el loader compartido**

Implementar `load_prophet_models_bundle(...)` en `notebooks/utils.py` para leer `modelos_prophet_bundle`.

- [ ] **Step 2: Crear el notebook 08**

Incluir secciones para:
- contrato y checkpoints de entrada (`05`, `06` y `07`);
- definición del split temporal y de la variante Prophet mínima;
- bloque `solar` con `directa` y `residual`;
- bloque `eolica` con `directa` y `residual`;
- bloque `demanda` con `directa` y `residual`;
- comparación global frente al mejor baseline del notebook 06 y frente a la familia estadística del notebook 07;
- validaciones y persistencia final.

Contrato mínimo de modelado:
- `Facebook Prophet` como familia única del notebook;
- regresores exógenos pequeños y defendibles por target;
- reconstrucción en MW absolutos para `residual`;
- métricas directamente comparables con el bundle de baselines.

Payload esperado:
- `prediction_rows` con `Target`, `Strategy`, timestamps, `PredictionMW`, `ActualMW` y error;
- `metric_rows` con métricas resumidas por target y estrategia;
- `comparison_rows` frente al mejor baseline del notebook 06 y a la mejor variante del notebook 07;
- `diagnostic_rows`;
- `validation_rows`;
- `prophet_metadata` con referencias explícitas a `07_modelos_estadisticos`, `06_baselines` y `05_dataset_modelado`.

- [ ] **Step 3: Ejecutar el notebook 08**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/08_prophet.ipynb \
  --output 08_prophet.executed.ipynb \
  --output-dir /tmp
```

Expected: ejecución completa sin errores y creación del artifact `modelos_prophet_bundle`.

### Task 3: Verificar encadenamiento 01→08 y contenido del bundle

**Files:**
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/08_prophet.ipynb` si la validación descubre un hueco contractual real

- [ ] **Step 1: Ejecutar la cadena completa desde base limpia**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
rm -f data/tfg.db
for nb in notebooks/01_fuentes_y_contexto.ipynb \
          notebooks/02_limpieza_y_estandarizacion.ipynb \
          notebooks/03_descripcion_datos.ipynb \
          notebooks/04_analisis_temporal.ipynb \
          notebooks/05_dataset_modelado.ipynb \
          notebooks/06_baselines.ipynb \
          notebooks/07_modelos_estadisticos.ipynb \
          notebooks/08_prophet.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
    --to notebook \
    --execute "$nb" \
    --output "$(basename "$nb" .ipynb).executed.ipynb" \
    --output-dir /tmp || exit 1
done
```

Expected: todos los notebooks ejecutan y `data/tfg.db` contiene los ocho artifacts.

- [ ] **Step 2: Verificar el artifact y el loader**

Run:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import load_prophet_models_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_prophet_models_bundle(conn)
assert payload is not None
assert 'prediction_rows' in payload
assert 'metric_rows' in payload
assert 'comparison_rows' in payload
assert { (row['Target'], row['Strategy']) for row in payload['metric_rows'] } == {
    ('solar', 'directa'), ('solar', 'residual'),
    ('eolica', 'directa'), ('eolica', 'residual'),
    ('demanda', 'directa'), ('demanda', 'residual'),
}
print('OK', len(payload['prediction_rows']), len(payload['metric_rows']), len(payload['comparison_rows']))
PY
```

Expected: `OK ...` con filas positivas para las seis combinaciones.

- [ ] **Step 3: Verificar entorno y sintaxis**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
```

Expected: compilación correcta y `No broken requirements found`.
