# Notebook 07 Modelos Estadisticos Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/07_modelos_estadisticos.ipynb` para evaluar la familia clásica `ARIMA/SARIMA/ARX` por target y estrategia, y persistir sus predicciones y métricas en SQLite comparables contra el bundle de baselines del notebook 06.

**Architecture:** El notebook leerá contractualmente el artifact previo `baselines_reference_bundle` del notebook 06 y reutilizará el `dataset_final_modelado` del notebook 05 para construir un bloque estadístico mínimo y reproducible. La familia clásica se condensará en tres variantes pequeñas (`ARIMA`, `SARIMA` y `ARX` vía `SARIMAX`), evaluadas sobre el mismo tramo final y persistidas en un único bundle con comparación frente al mejor baseline por combinación `target × estrategia`.

**Tech Stack:** Python 3.12, Jupyter, SQLite, matplotlib, statsmodels, utilidades compartidas en `notebooks/utils.py`.

---

### Task 1: Fijar el contrato del notebook 07 con un red test mínimo

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/07_modelos_estadisticos.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/docs/superpowers/plans/2026-04-12-notebook-07-modelos-estadisticos.md`

- [ ] **Step 1: Escribir una comprobación roja**

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/07_modelos_estadisticos.ipynb')
assert nb.exists(), 'Falta 07_modelos_estadisticos.ipynb'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
try:
    row = conn.execute(
        """
        select 1
        from notebook_artifacts
        where notebook_key='07_modelos_estadisticos'
          and artifact_name='modelos_estadisticos_bundle'
        """
    ).fetchone()
except sqlite3.OperationalError as exc:
    raise AssertionError(f'Rojo valido: esquema o artifact ausente ({exc})')
assert row is not None, 'Falta el artifact modelos_estadisticos_bundle'
PY
```

- [ ] **Step 2: Ejecutar la comprobación y verificar que falla**

Run: el bloque anterior.
Expected: `AssertionError` por notebook o artifact inexistente.

### Task 2: Implementar el notebook 07 y su loader ligero

**Files:**
- Create: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/07_modelos_estadisticos.ipynb`
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/utils.py`

- [ ] **Step 1: Añadir el loader compartido**

Implementar `load_statistical_models_bundle(...)` en `notebooks/utils.py` para leer `modelos_estadisticos_bundle`.

- [ ] **Step 2: Crear el notebook 07**

Incluir secciones para:
- contrato y checkpoints de entrada (`05` y `06`);
- definición del split y de la familia clásica;
- bloque `solar` con `directa` y `residual`;
- bloque `eolica` con `directa` y `residual`;
- bloque `demanda` con `directa` y `residual`;
- comparación global frente a baselines;
- validaciones y persistencia final.

Familia mínima:
- `ARIMA`
- `SARIMA`
- `ARX` con exógenas mínimas y defendibles

Payload esperado:
- `prediction_rows` con `Target`, `Strategy`, `ModelFamily`, timestamps, predicción y valor real;
- `metric_rows` comparables en escala absoluta;
- `comparison_rows` frente al mejor baseline del notebook 06;
- `validation_rows`;
- `statistical_metadata` con `source_notebook=06_baselines`, `source_artifact=baselines_reference_bundle`, más referencia explícita al artifact `dataset_final_modelado`.

- [ ] **Step 3: Ejecutar el notebook 07**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/07_modelos_estadisticos.ipynb \
  --output 07_modelos_estadisticos.executed.ipynb \
  --output-dir /tmp
```

Expected: ejecución completa sin errores y creación del artifact `modelos_estadisticos_bundle`.

### Task 3: Verificar encadenamiento 01→07 y contenido del bundle

**Files:**
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/05_dataset_modelado.ipynb` solo si el notebook 07 descubre una carencia contractual real
- Modify: `/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/06_baselines.ipynb` solo si 07 descubre un gap real en la comparación contractual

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
          notebooks/07_modelos_estadisticos.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert \
    --to notebook \
    --execute "$nb" \
    --output "$(basename "$nb" .ipynb).executed.ipynb" \
    --output-dir /tmp || exit 1
done
```

Expected: todos los notebooks ejecutan y `data/tfg.db` contiene los siete artifacts.

- [ ] **Step 2: Verificar el artifact y el loader**

Run:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import load_statistical_models_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_statistical_models_bundle(conn)
assert payload is not None
assert 'prediction_rows' in payload
assert 'metric_rows' in payload
assert 'comparison_rows' in payload
assert any(row['ModelFamily'] == 'ARIMA' for row in payload['metric_rows'])
assert any(row['ModelFamily'] == 'SARIMA' for row in payload['metric_rows'])
assert any(row['ModelFamily'] == 'ARX' for row in payload['metric_rows'])
assert { (row['Target'], row['Strategy']) for row in payload['metric_rows'] } == {
    ('solar', 'directa'), ('solar', 'residual'),
    ('eolica', 'directa'), ('eolica', 'residual'),
    ('demanda', 'directa'), ('demanda', 'residual'),
}
print('OK', len(payload['prediction_rows']), len(payload['metric_rows']), len(payload['comparison_rows']))
PY
```

Expected: `OK ...` con filas positivas y presencia de las tres variantes clásicas.

- [ ] **Step 3: Verificar entorno y sintaxis**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
```

Expected: compilación correcta y `No broken requirements found`.
