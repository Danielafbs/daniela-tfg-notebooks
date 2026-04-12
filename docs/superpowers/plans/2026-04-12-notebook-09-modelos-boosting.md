# Notebook 09 Modelos Boosting Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/09_modelos_boosting.ipynb` como bloque académico de boosting tabular con `LightGBM`, enlazado a los checkpoints previos y con validación real en el `.venv`.

**Architecture:** El notebook leerá `dataset_final_modelado` del notebook 05, `baselines_reference_bundle` del 06, `modelos_estadisticos_bundle` del 07 y `modelos_prophet_bundle` del 08. Entrenará una variante mínima y defendible de `LightGBM` por combinación `target × estrategia`, evaluará el holdout final de 24 horas, comparará contra baselines y familias previas, y persistirá un bundle SQLite listo para el notebook 10.

**Tech Stack:** Python, pandas, lightgbm, matplotlib, sqlite3, Jupyter, helpers de `notebooks/utils.py`.

---

### Task 1: Fijar contrato y prueba roja

**Files:**
- Create: `notebooks/09_modelos_boosting.ipynb`
- Create: `docs/superpowers/plans/2026-04-12-notebook-09-modelos-boosting.md`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Verificar que el notebook y su artifact aún no existen**

Run:

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/09_modelos_boosting.ipynb')
assert nb.exists(), 'Falta 09_modelos_boosting.ipynb'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
try:
    row = conn.execute(
        """
        select 1
        from notebook_artifacts
        where notebook_key='09_modelos_boosting'
          and artifact_name='modelos_boosting_bundle'
        """
    ).fetchone()
except sqlite3.OperationalError as exc:
    raise AssertionError(f'Rojo valido: esquema o artifact ausente ({exc})')
assert row is not None, 'Falta el artifact modelos_boosting_bundle'
PY
```

Expected: fallo porque todavía no existe el notebook 09 ni su bundle persistido.

- [ ] **Step 2: Confirmar el contrato real de entrada**

Run commands to inspect:

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import open_sqlite_connection, load_modeling_dataset

conn = open_sqlite_connection()
payload = load_modeling_dataset(conn)
for target, rows in payload['gold_master_by_target'].items():
    print(target, len(rows), sorted(rows[0].keys())[:12])
PY
```

Expected: soporte temporal suficiente y columnas de features disponibles sin inventar nuevas dependencias.

### Task 2: Implementar notebook 09 y loader compartido

**Files:**
- Create: `notebooks/09_modelos_boosting.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Añadir loader del bundle de boosting a `utils.py`**

Implement:
- `load_boosting_models_bundle(connection, artifact_name='modelos_boosting_bundle')`
- exportarlo en `__all__`

- [ ] **Step 2: Crear el notebook 09 con estructura paralela al 08**

El notebook debe incluir:
- contrato del bloque y arranque con checkpoints 05, 06, 07 y 08
- definición mínima de features por `target × estrategia`
- entrenamiento `LightGBMRegressor` con holdout final de 24 horas
- secciones separadas para `solar`, `eolica` y `demanda`
- comparación global frente a baselines, estadísticos y Prophet
- validación contractual del notebook 09
- persistencia del bundle `modelos_boosting_bundle`
- footer con leído / generado / persistido / siguiente notebook `10_modelos_secuenciales`

- [ ] **Step 3: Mantener el alcance académico y mínimo**

Incluir solo:
- una variante razonable por combinación
- métricas comparables (`MAE`, `RMSE`, `NMAE_pct`, `sMAPE_pct`, `BiasMW`)
- diagnósticos ligeros pero defendibles (importancias, error horario, flags de comparabilidad)

Excluir:
- tuning grande
- validación rolling compleja
- ingeniería adicional no respaldada por el spec

### Task 3: Verificación completa en el entorno protegido

**Files:**
- Modify: `data/tfg.db` durante ejecución

- [ ] **Step 1: Ejecutar el notebook 09 de forma aislada**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/09_modelos_boosting.ipynb --output 09_modelos_boosting.executed.ipynb --output-dir /tmp
```

Expected: ejecución completa sin errores.

- [ ] **Step 2: Ejecutar la cadena 01→09 desde SQLite vacío**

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
          notebooks/08_prophet.ipynb \
          notebooks/09_modelos_boosting.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$nb" .ipynb).executed.ipynb" --output-dir /tmp || exit 1
done
```

Expected: toda la cadena ejecuta y deja `09_modelos_boosting|modelos_boosting_bundle` en SQLite.

- [ ] **Step 3: Verificar loader, sintaxis y entorno**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import load_boosting_models_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_boosting_models_bundle(conn)
assert payload is not None
assert 'prediction_rows' in payload
assert 'metric_rows' in payload
assert 'comparison_rows' in payload
assert 'validation_rows' in payload
print('ok', len(payload['prediction_rows']), len(payload['metric_rows']), len(payload['comparison_rows']))
PY
```

Expected:
- `py_compile` sin salida
- `pip check` con `No broken requirements found`
- loader devuelve conteos coherentes para predicciones, métricas y comparaciones
