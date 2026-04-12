# Notebook 06 Baselines Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/06_baselines.ipynb` para evaluar los baselines mínimos del TFG por target y estrategia, y persistir sus predicciones y métricas en SQLite.

**Architecture:** El notebook leerá el checkpoint `dataset_final_modelado` del notebook 05, construirá un bloque homogéneo de predicciones baseline en formato largo y resumirá métricas comparables por target, estrategia y baseline. `notebooks/utils.py` solo se ampliará con loaders puntuales para el nuevo artefacto, manteniendo el repo notebook-first y sin introducir librerías ni módulos adicionales.

**Tech Stack:** Python 3.12, Jupyter, SQLite, matplotlib, utilidades compartidas en `notebooks/utils.py`.

---

### Task 1: Fijar el contrato del notebook 06 con un red test mínimo

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/06_baselines.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/docs/superpowers/plans/2026-04-12-notebook-06-baselines.md`

- [ ] **Step 1: Escribir una comprobación roja**

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/06_baselines.ipynb')
assert nb.exists(), 'Falta 06_baselines.ipynb'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
try:
    row = conn.execute(
        """
        select 1
        from notebook_artifacts
        where notebook_key='06_baselines'
          and artifact_name='baselines_reference_bundle'
        """
    ).fetchone()
except sqlite3.OperationalError as exc:
    raise AssertionError(f'Rojo valido: esquema o artifact ausente ({exc})')
assert row is not None, 'Falta el artifact baselines_reference_bundle'
PY
```

- [ ] **Step 2: Ejecutar la comprobación y verificar que falla**

Run: el bloque anterior.
Expected: `AssertionError` por notebook o artifact inexistente.

### Task 2: Implementar el notebook y el loader del artifact

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/06_baselines.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/utils.py`

- [ ] **Step 1: Añadir el loader compartido**

Implementar un helper `load_baselines_bundle(...)` en `notebooks/utils.py` que lea el artifact `baselines_reference_bundle` del notebook 06.

- [ ] **Step 2: Crear el notebook 06**

Incluir secciones para:
- contrato y checkpoint de entrada;
- diseño del experimento baseline;
- resultados por target y estrategia;
- validaciones de coherencia del MAE;
- persistencia final y footer contractual.

Baselines mínimos:
- persistencia diaria
- persistencia semanal
- forecast oficial ESIOS
- P48 cuando aplique y sea trazable

Payload esperado:
- predicciones en formato largo
- métricas por target, estrategia y baseline
- tablas resumen visibles
- metadata del bloque baseline
- flags de trazabilidad por baseline y referencia explícita a `source_notebook=05_dataset_modelado` + `source_artifact=dataset_final_modelado`

- [ ] **Step 3: Ejecutar el notebook 06**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/06_baselines.ipynb \
  --output 06_baselines.executed.ipynb \
  --output-dir /tmp
```

Expected: ejecución completa sin errores y creación del artifact `baselines_reference_bundle`.

### Task 3: Verificar el encadenamiento 01→06 y el contenido del checkpoint

**Files:**
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/04_analisis_temporal.ipynb` solo si el encadenamiento revela una ruptura contractual real
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/05_dataset_modelado.ipynb` solo si el notebook 06 descubre una carencia contractual real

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
          notebooks/06_baselines.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
    --to notebook \
    --execute "$nb" \
    --output "$(basename "$nb" .ipynb).executed.ipynb" \
    --output-dir /tmp || exit 1
done
```

Expected: todos los notebooks ejecutan y `data/tfg.db` contiene los seis artifacts.

- [ ] **Step 2: Verificar el artifact y el loader**

Run:

```bash
python3 - <<'PY'
import sqlite3, json
from notebooks.utils import load_baselines_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_baselines_bundle(conn)
assert payload is not None
assert 'prediction_rows' in payload
assert 'metric_rows' in payload
assert any(row['Baseline'] == 'persistencia_diaria' for row in payload['metric_rows'])
assert any(row['Baseline'] == 'persistencia_semanal' for row in payload['metric_rows'])
assert any(row['Baseline'] == 'forecast_esios' for row in payload['metric_rows'])
assert any(row['Baseline'] == 'p48' for row in payload['metric_rows'])
assert { (row['Target'], row['Strategy']) for row in payload['metric_rows'] } == {
    ('solar', 'directa'),
    ('solar', 'residual'),
    ('eolica', 'directa'),
    ('eolica', 'residual'),
    ('demanda', 'directa'),
    ('demanda', 'residual'),
}
print('OK', len(payload['prediction_rows']), len(payload['metric_rows']))
PY
```

Expected: `OK ...` con filas positivas y presencia de los baselines obligatorios.

- [ ] **Step 3: Verificar entorno y sintaxis**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
```

Expected: compilación correcta y `No broken requirements found`.
