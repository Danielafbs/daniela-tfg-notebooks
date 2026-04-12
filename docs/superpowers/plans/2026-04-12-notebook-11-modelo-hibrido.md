# Notebook 11 Modelo Hibrido Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear `notebooks/11_modelo_hibrido.ipynb` como bloque academico de modelos hibridos, enlazado al flujo 01→10 y validado de forma real en el `.venv`.

**Architecture:** El notebook leera `dataset_final_modelado` del 05 y los bundles de 07, 08, 09 y 10 para construir tres hibridos exigidos por el spec: `LightGBM + LSTM`, `ARIMA + LightGBM` y `Prophet + LightGBM`. La combinacion sera minima, trazable y controlable para un TFG notebook-first: un ensamblado ligero por promedio ponderado o correccion residual simple, sin abrir stacking complejo ni tuning adicional, y persistiendo un bundle SQLite listo para alimentar el notebook 12.

**Tech Stack:** Python, pandas, numpy, matplotlib, sqlite3, Jupyter, helpers de `notebooks/utils.py`.

---

### Task 0: Fijar el contrato hibrido y el alcance academico

**Files:**
- Create: `notebooks/11_modelo_hibrido.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Mantener el bloque hibrido dentro del spec**

El notebook debe probar solo estas tres combinaciones:
- `LightGBM + LSTM`
- `ARIMA + LightGBM`
- `Prophet + LightGBM`

Y debe dejar explicito que:
- reutiliza predicciones ya generadas en 07→10;
- no sustituye a los modelos base, sino que combina sus salidas;
- no abre una fase de tuning ni meta-modelado opaco;
- sigue usando solo informacion ex-ante y checkpoints ya persistidos.

- [ ] **Step 2: Exigir narrativa academica y comparacion clara**

El notebook debe contener:
- introduccion metodologica del por que del bloque hibrido;
- contrato de entrada y mapa de dependencias;
- una seccion por combinacion hibrida;
- tablas de metricas, comparaciones y validaciones;
- graficas observada vs predicha por target;
- footer contractual con leido / generado / persistido / siguiente notebook.

### Task 1: Prueba roja y confirmacion de entradas

**Files:**
- Create: `docs/superpowers/plans/2026-04-12-notebook-11-modelo-hibrido.md`
- Create: `notebooks/11_modelo_hibrido.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Verificar que el notebook 11 y su artifact no existen**

Run:

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

nb = Path('/Users/miguel/Dev/daniela-tfg-notebooks/notebooks/11_modelo_hibrido.ipynb')
assert not nb.exists(), 'Rojo invalido: el notebook 11 ya existe antes de implementarlo'

conn = sqlite3.connect('/Users/miguel/Dev/daniela-tfg-notebooks/data/tfg.db')
row = conn.execute(
    """
    select 1
    from notebook_artifacts
    where notebook_key='11_modelo_hibrido'
      and artifact_name='modelos_hibridos_bundle'
    """
).fetchone()
assert row is None, 'Rojo invalido: el artifact modelos_hibridos_bundle ya existe antes de implementarlo'
PY
```

Expected: fallo porque el notebook 11 y su artifact todavia no existen.

- [ ] **Step 2: Confirmar que los bundles 07→10 son cargables y combinables**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
python3 - <<'PY'
import sys
sys.path.insert(0, 'notebooks')
from utils import (
    open_sqlite_connection,
    load_modeling_dataset,
    load_statistical_models_bundle,
    load_prophet_models_bundle,
    load_boosting_models_bundle,
    load_sequential_models_bundle,
)

conn = open_sqlite_connection()
assert load_modeling_dataset(conn) is not None
assert load_statistical_models_bundle(conn) is not None
assert load_prophet_models_bundle(conn) is not None
assert load_boosting_models_bundle(conn) is not None
assert load_sequential_models_bundle(conn) is not None
print('ok')
PY
```

Expected: `ok`.

### Task 2: Implementar loader compartido y notebook 11

**Files:**
- Create: `notebooks/11_modelo_hibrido.ipynb`
- Modify: `notebooks/utils.py`

- [ ] **Step 1: Anadir loader del bundle hibrido a `utils.py`**

Implementar:
- `load_hybrid_models_bundle(connection, artifact_name='modelos_hibridos_bundle')`
- exportarlo en `__all__`

- [ ] **Step 2: Crear el notebook 11 con la misma gramatica de 07-10**

El notebook debe incluir:
- arranque contractual con checkpoints 05, 07, 08, 09 y 10;
- construccion de tres familias hibridas sobre predicciones alineadas por `target`, `strategy` y `TargetTimeUTC`;
- una politica de combinacion simple y trazable por familia;
- secciones separadas para `solar`, `eolica` y `demanda`;
- comparacion global frente a baselines y frente a los mejores modelos base de 07→10;
- validacion contractual del notebook 11;
- persistencia del bundle `modelos_hibridos_bundle`;
- footer con siguiente notebook `12_comparacion_modelos`.

- [ ] **Step 3: Mantener el alcance minimo y defendible**

Incluir solo:
- combinacion ligera de salidas ya calculadas;
- metricas comparables (`MAE`, `RMSE`, `NMAE_pct`, `sMAPE_pct`, `BiasMW`);
- diagnosticos minimos de estabilidad y peso de combinacion;
- metadata trazable de notebooks fuente.

Excluir:
- stacking con un meta-modelo nuevo;
- optimizacion costosa de pesos;
- nuevas familias o dependencias;
- rolling-origin grande;
- reentrenar por completo los modelos base dentro del notebook 11.

### Task 3: Verificacion completa en el entorno protegido

**Files:**
- Modify: `data/tfg.db` durante ejecucion

- [ ] **Step 1: Ejecutar el notebook 11 de forma aislada**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/11_modelo_hibrido.ipynb --output 11_modelo_hibrido.executed.ipynb --output-dir /tmp
```

Expected: ejecucion completa sin errores.

- [ ] **Step 2: Ejecutar la cadena 01→11 desde SQLite vacio**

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
          notebooks/10_modelos_secuenciales.ipynb \
          notebooks/11_modelo_hibrido.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$nb" .ipynb).executed.ipynb" --output-dir /tmp || exit 1
done
```

Expected: toda la cadena ejecuta y deja `11_modelo_hibrido|modelos_hibridos_bundle` en SQLite.

- [ ] **Step 3: Verificar loader, sintaxis y entorno**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
python3 - <<'PY'
import sys
sys.path.insert(0, '/Users/miguel/Dev/daniela-tfg-notebooks/notebooks')
from utils import load_hybrid_models_bundle, open_sqlite_connection

conn = open_sqlite_connection()
payload = load_hybrid_models_bundle(conn)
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
- loader devuelve conteos coherentes para predicciones, metricas y comparaciones.
