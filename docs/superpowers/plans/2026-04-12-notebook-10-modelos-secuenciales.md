# Notebook 10 Modelos Secuenciales Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/10_modelos_secuenciales.ipynb` como bloque académico de modelos secuenciales con `LSTM` en PyTorch, enlazado a la cadena 01→09 y validado de forma real en el `.venv`.

**Architecture:** El notebook leerá contractualmente `dataset_final_modelado` del notebook 05, `baselines_reference_bundle` del 06, `modelos_estadisticos_bundle` del 07, `modelos_prophet_bundle` del 08 y `modelos_boosting_bundle` del 09. Entrenará una sola variante `LSTM` pequeña y defendible por combinación `target × estrategia`, usando una ventana secuencial corta como decisión metodológica inicial, predictores ex-ante seguros y un holdout final compacto y reproducible, y persistirá un bundle SQLite listo para alimentar el notebook 11.

**Tech Stack:** Python, pandas, torch, matplotlib, sqlite3, Jupyter, helpers de `notebooks/utils.py`.

---

### Task 0: Precondición del modelo y contrato académico

**Files:**
- Create: `notebooks/10_modelos_secuenciales.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Tratar la LSTM del notebook 10 como variante mínima ya autocontenida y verificable**

El notebook debe dejar explícito que:
- implementa una `LSTM` pequeña desde cero con PyTorch;
- mantiene una única variante defendible por `target × estrategia`;
- no pretende sustituir al resto de familias ni abrir fase de tuning;
- usa solo información ex-ante ya disponible en `dataset_final_modelado`.

- [ ] **Step 2: Exigir narrativa académica y visualización mínima**

El notebook debe contener:
- introducción metodológica en Markdown;
- contrato de entrada y decisión de diseño de la familia secuencial;
- tablas de métricas y diagnósticos;
- gráficos observada vs predicha por target;
- footer contractual con leído / generado / persistido / siguiente notebook.

### Task 1: Fijar contrato y prueba roja

**Files:**
- Create: `docs/superpowers/plans/2026-04-12-notebook-10-modelos-secuenciales.md`
- Create: `notebooks/10_modelos_secuenciales.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Verificar que el notebook y su artifact aún no existen**

Run:

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/10_modelos_secuenciales.ipynb')
assert not nb.exists(), 'Rojo inválido: el notebook 10 ya existe antes de implementarlo'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
row = conn.execute(
    """
    select 1
    from notebook_artifacts
    where notebook_key='10_modelos_secuenciales'
      and artifact_name='modelos_secuenciales_bundle'
    """
).fetchone()
assert row is None, 'Rojo inválido: el artifact modelos_secuenciales_bundle ya existe antes de implementarlo'
PY
```

Expected: fallo porque todavía no existe el notebook 10 ni su bundle persistido.

- [ ] **Step 2: Confirmar el contrato real de entrada**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
python3 - <<'PY'
import sys
sys.path.insert(0, 'notebooks')
from utils import (
    open_sqlite_connection,
    load_modeling_dataset,
    load_baselines_bundle,
    load_statistical_models_bundle,
    load_prophet_models_bundle,
    load_boosting_models_bundle,
)

conn = open_sqlite_connection()
modeling = load_modeling_dataset(conn)
assert modeling is not None
for target, rows in modeling['gold_master_by_target'].items():
    print(target, len(rows), sorted(rows[0].keys())[:15])
for name, loader in [
    ('06', load_baselines_bundle),
    ('07', load_statistical_models_bundle),
    ('08', load_prophet_models_bundle),
    ('09', load_boosting_models_bundle),
]:
    payload = loader(conn)
    assert payload is not None
    print(name, len(payload['metric_rows']))
PY
```

Expected: entradas disponibles y bundle previo 06→09 cargable sin inventar nuevas dependencias.

### Task 2: Implementar loader compartido y notebook 10

**Files:**
- Create: `notebooks/10_modelos_secuenciales.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Añadir loader del bundle secuencial a `utils.py`**

Implement:
- `load_sequential_models_bundle(connection, artifact_name='modelos_secuenciales_bundle')`
- exportarlo en `__all__`

- [ ] **Step 2: Crear el notebook 10 con la misma gramática de 07-09**

El notebook debe incluir:
- arranque contractual con checkpoints 05, 06, 07, 08 y 09;
- una sola variante `LSTM` pequeña por `target × estrategia`, con PyTorch;
- ventana secuencial corta y reproducible, presentada como decisión metodológica inicial justificada por el tamaño del panel y ajustable si la muestra lo exige;
- secciones separadas para `solar`, `eolica` y `demanda`;
- comparación global frente a baselines, estadísticos, Prophet y LightGBM;
- validación contractual del notebook 10;
- persistencia del bundle `modelos_secuenciales_bundle`;
- footer con leído / generado / persistido / siguiente notebook `11_modelo_hibrido`.

- [ ] **Step 3: Mantener el alcance académico y mínimo**

Incluir solo:
- una arquitectura `LSTM` pequeña y estable;
- normalización ajustada solo con train para evitar leakage;
- pocas exógenas por target, todas ex-ante y ya presentes en `dataset_final_modelado`;
- métricas comparables (`MAE`, `RMSE`, `NMAE_pct`, `sMAPE_pct`, `BiasMW`);
- diagnósticos ligeros pero defendibles (pérdida final, ventana usada, tamaño de train, error horario).

Excluir:
- GRU, Transformer o encoder-decoder;
- tuning grande o múltiples grids;
- rolling-origin costoso;
- features observadas o no garantizadas ex-ante;
- nuevas dependencias o helpers fuera de `utils.py`.

### Task 3: Verificación completa en el entorno protegido

**Files:**
- Modify: `data/tfg.db` durante ejecución

- [ ] **Step 1: Ejecutar el notebook 10 de forma aislada**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/10_modelos_secuenciales.ipynb --output 10_modelos_secuenciales.executed.ipynb --output-dir /tmp
```

Expected: ejecución completa sin errores.

- [ ] **Step 2: Ejecutar la cadena 01→10 desde SQLite vacío**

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
          notebooks/09_modelos_boosting.ipynb \
          notebooks/10_modelos_secuenciales.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$nb" .ipynb).executed.ipynb" --output-dir /tmp || exit 1
done
```

Expected: toda la cadena ejecuta y deja `10_modelos_secuenciales|modelos_secuenciales_bundle` en SQLite.

- [ ] **Step 3: Verificar loader, sintaxis y entorno**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import load_sequential_models_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_sequential_models_bundle(conn)
assert payload is not None
assert 'prediction_rows' in payload
assert 'metric_rows' in payload
assert 'comparison_rows' in payload
assert 'validation_rows' in payload
print('ok', len(payload['prediction_rows']), len(payload['metric_rows']), len(payload['comparison_rows']))
PY
```

Expected:
- `py_compile` sin salida;
- `pip check` con `No broken requirements found`;
- loader devuelve conteos coherentes para predicciones, métricas y comparaciones.
