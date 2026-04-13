# Notebooks 12-15 Cierre Final Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Completar el cierre del TFG notebook-first creando `12_comparacion_modelos.ipynb`, `13_net_load_y_duck_curve.ipynb`, `14_demanda_residual_y_precio.ipynb` y `15_conclusiones.ipynb`, dejando la cadena 01→15 ejecutable y consistente con el spec.

**Architecture:** El notebook 12 consolidará métricas y seleccionará ganadores por `target × estrategia` leyendo 06→11. El 13 derivará `net load`, cobertura y `duck curve` a partir de las tres series observadas del panel limpio; el 14 enlazará la demanda residual analítica con una muestra reproducible y compacta de precios OMIE alineada al panel notebook-first; y el 15 cerrará el TFG consumiendo los artifacts previos y sintetizando hallazgos, límites y trabajo futuro. El repo también recibirá el ajuste mínimo de `pyproject.toml` exigido por el spec final.

**Tech Stack:** Python, pandas, numpy, matplotlib, sqlite3, Jupyter, helpers de `notebooks/utils.py`.

---

### Task 0: Fijar el contrato del tramo final

**Files:**
- Create: `docs/superpowers/plans/2026-04-13-notebooks-12-15-cierre-final.md`
- Create: `notebooks/12_comparacion_modelos.ipynb`
- Create: `notebooks/13_net_load_y_duck_curve.ipynb`
- Create: `notebooks/14_demanda_residual_y_precio.ipynb`
- Create: `notebooks/15_conclusiones.ipynb`
- Modify: `notebooks/utils.py`
- Modify: `pyproject.toml`

- [ ] **Step 1: Mantener el cierre dentro del spec**

Respetar explícitamente:
- `12` elige el mejor modelo por `solar/eolica/demanda × directa/residual`;
- `13` calcula `net load`, perfiles, `duck curve` y porcentaje de demanda cubierto por solar y eólica;
- `14` relaciona demanda residual y precio, con uso exclusivo del bloque OMIE en este notebook;
- `15` es cierre académico, no otro notebook de modelado.

- [ ] **Step 2: No abrir alcance fuera del cuerpo principal**

Excluir:
- `curtailment` real;
- excedente renovable como resultado principal;
- BESS como entregable principal;
- nuevas familias de modelos o nuevos servicios externos.

### Task 1: Prueba roja y precondiciones

**Files:**
- Create: `notebooks/12_comparacion_modelos.ipynb`
- Create: `notebooks/13_net_load_y_duck_curve.ipynb`
- Create: `notebooks/14_demanda_residual_y_precio.ipynb`
- Create: `notebooks/15_conclusiones.ipynb`
- Modify: `data/tfg.db` durante ejecución

- [ ] **Step 1: Verificar que 12→15 y sus artifacts aún no existen**

Run:

```bash
python3 - <<'PY'
from pathlib import Path
import sqlite3

root = Path('/Users/miguel/Dev/daniela-tfg-notebooks')
expected = [
    ('12_comparacion_modelos.ipynb', '12_comparacion_modelos', 'comparacion_modelos_bundle'),
    ('13_net_load_y_duck_curve.ipynb', '13_net_load_y_duck_curve', 'net_load_duck_curve_bundle'),
    ('14_demanda_residual_y_precio.ipynb', '14_demanda_residual_y_precio', 'demanda_residual_precio_bundle'),
    ('15_conclusiones.ipynb', '15_conclusiones', 'conclusiones_resumen'),
]

conn = sqlite3.connect(root / 'data' / 'tfg.db')
for notebook_filename, notebook_key, artifact_name in expected:
    assert not (root / 'notebooks' / notebook_filename).exists(), f'Rojo invalido: {notebook_filename} ya existe'
    row = conn.execute(
        '''
        select 1 from notebook_artifacts
        where notebook_key = ? and artifact_name = ?
        ''',
        (notebook_key, artifact_name),
    ).fetchone()
    assert row is None, f'Rojo invalido: {notebook_key}|{artifact_name} ya existe'
print('Rojo valido: faltan notebooks 12→15 y sus artifacts')
PY
```

- [ ] **Step 2: Confirmar que 06→11 son cargables**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'notebooks')
from utils import (
    open_sqlite_connection,
    load_baselines_bundle,
    load_statistical_models_bundle,
    load_prophet_models_bundle,
    load_boosting_models_bundle,
    load_sequential_models_bundle,
    load_hybrid_models_bundle,
)

conn = open_sqlite_connection()
for loader in [
    load_baselines_bundle,
    load_statistical_models_bundle,
    load_prophet_models_bundle,
    load_boosting_models_bundle,
    load_sequential_models_bundle,
    load_hybrid_models_bundle,
]:
    assert loader(conn) is not None
print('ok')
PY
```

### Task 2: Alinear `utils.py` y `pyproject.toml` con el cierre final

**Files:**
- Modify: `notebooks/utils.py`
- Modify: `pyproject.toml`

- [ ] **Step 1: Añadir loaders de los artifacts 12→15**

Implementar en `utils.py`:
- `load_model_comparison_bundle(...)`
- `load_net_load_duck_curve_bundle(...)`
- `load_residual_price_bundle(...)`
- `load_conclusions_summary(...)`

- [ ] **Step 2: Añadir el ajuste mínimo de packaging del spec final**

Actualizar `pyproject.toml` para incluir:
- `[project.optional-dependencies]`
- grupo `notebook`
- grupo `ml`
- grupo `dl`
- `scipy>=1.12`
- `astral>=3.2`

Sin reestructurar más de lo necesario el packaging del repo.

### Task 3: Implementar `12_comparacion_modelos.ipynb`

**Files:**
- Create: `notebooks/12_comparacion_modelos.ipynb`

- [ ] **Step 1: Consolidar métricas de 06→11**

Leer bundles de:
- `06_baselines`
- `07_modelos_estadisticos`
- `08_prophet`
- `09_modelos_boosting`
- `10_modelos_secuenciales`
- `11_modelo_hibrido`

Homogeneizar columnas mínimas:
- `Target`
- `Strategy`
- `ModelFamily`
- `MAE`
- `RMSE`
- `NMAE_pct`
- `sMAPE_pct`
- `BiasMW`

- [ ] **Step 2: Elegir el ganador por combinación**

Construir:
- ranking por `target × strategy`
- ganador final por cada una de las 6 combinaciones
- comparación `directa` vs `residual`

Persistir:
- `comparacion_modelos_bundle`

### Task 4: Implementar `13_net_load_y_duck_curve.ipynb`

**Files:**
- Create: `notebooks/13_net_load_y_duck_curve.ipynb`

- [ ] **Step 1: Construir la tabla analítica observada**

Usar las tres series observadas del panel notebook-first para derivar:
- `net_load = demand - solar - wind`
- cobertura conjunta solar+eólica sobre demanda
- perfiles horarios
- perfiles diarios o agregados por día

- [ ] **Step 2: Visualizar y validar la duck curve**

Incluir:
- serie horaria de `net_load`
- perfil intradía medio
- representación de `duck curve`
- tabla de validación algebraica

Persistir:
- `net_load_duck_curve_bundle`

### Task 5: Implementar `14_demanda_residual_y_precio.ipynb`

**Files:**
- Create: `notebooks/14_demanda_residual_y_precio.ipynb`

- [ ] **Step 1: Construir la muestra reproducible de precio horario tipo OMIE**

Mantener el bloque OMIE exclusivo de este notebook, con una muestra compacta y reproducible alineada al panel notebook-first, sin depender de llamadas de red en la ejecución.

- [ ] **Step 2: Analizar la relación residual-precio**

Calcular:
- demanda residual o `net load` analítico
- correlaciones
- dispersiones
- distribuciones
- lectura por hora, estación y régimen operativo

Persistir:
- `demanda_residual_precio_bundle`

### Task 6: Implementar `15_conclusiones.ipynb`

**Files:**
- Create: `notebooks/15_conclusiones.ipynb`

- [ ] **Step 1: Sintetizar el cierre académico**

Leer:
- `comparacion_modelos_bundle`
- `net_load_duck_curve_bundle`
- `demanda_residual_precio_bundle`

Construir una narrativa breve con:
- hallazgos
- comparación final de familias y estrategias
- interpretación por target
- límites del trabajo
- trabajo futuro

- [ ] **Step 2: Persistir solo un cierre ligero**

Como máximo, guardar:
- `conclusiones_resumen`

Con resumen de ganadores, hallazgos y límites, sin duplicar tablas grandes.

### Task 7: Verificación completa del repo 01→15

**Files:**
- Modify: `data/tfg.db` durante ejecución

- [ ] **Step 1: Ejecutar 12→15 de forma aislada**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
for nb in notebooks/12_comparacion_modelos.ipynb \
          notebooks/13_net_load_y_duck_curve.ipynb \
          notebooks/14_demanda_residual_y_precio.ipynb \
          notebooks/15_conclusiones.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$nb" .ipynb).executed.ipynb" --output-dir /tmp || exit 1
done
```

- [ ] **Step 2: Ejecutar la cadena completa 01→15 desde SQLite vacío**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
rm -f data/tfg.db
for nb in notebooks/0*.ipynb notebooks/1*.ipynb; do
  MPLBACKEND=Agg ./.venv/bin/python -m jupyter nbconvert --to notebook --execute "$nb" --output "$(basename "$nb" .ipynb).executed.ipynb" --output-dir /tmp || exit 1
done
```

- [ ] **Step 3: Verificar loaders, sintaxis y entorno**

Run:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
./.venv/bin/python -m py_compile notebooks/utils.py
./.venv/bin/python -m pip check
./.venv/bin/python - <<'PY'
import sys
sys.path.insert(0, 'notebooks')
from utils import (
    open_sqlite_connection,
    load_model_comparison_bundle,
    load_net_load_duck_curve_bundle,
    load_residual_price_bundle,
    load_conclusions_summary,
)

conn = open_sqlite_connection()
assert load_model_comparison_bundle(conn) is not None
assert load_net_load_duck_curve_bundle(conn) is not None
assert load_residual_price_bundle(conn) is not None
assert load_conclusions_summary(conn) is not None
print('ok')
PY
```
