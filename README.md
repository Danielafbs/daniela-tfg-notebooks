# Daniela TFG Notebooks

Repositorio `notebook-first` para el TFG de forecasting energético peninsular
(solar, eólica y demanda). La base inicial está pensada para trabajar desde
Jupyter, con checkpoints ligeros en SQLite y un primer notebook de contexto
metodológico.

## Arranque rápido

Sitúate en el repo:

```bash
cd /Users/miguel/Dev/daniela-tfg-notebooks
```

### 1. Crear y activar un entorno aislado

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar dependencias

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

### 3. Preparar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y completa al menos:

- `ESIOS_API_KEY`

El resto de variables ya vienen con los valores base del proyecto:

- `OMIE_BASE_URL=https://www.omie.es/es`
- `OPEN_METEO_POINTS=43.36,-8.41;43.46,-3.80;42.34,-3.70;41.65,-4.72;41.65,-0.88;41.62,0.62;40.42,-3.70;39.47,-6.37;39.47,-0.38;37.39,-5.99;37.99,-1.13;36.84,-2.46`
- `PENINSULAR_TIMEZONE=Europe/Madrid`
- `TRAINING_START=2024-01-01`
- `TRAINING_END=2026-04-06`
- `DB_PATH=./data/tfg.db`

## Trabajo interactivo con Jupyter

Si quieres registrar el kernel del entorno para usarlo desde Jupyter:

```bash
python -m ipykernel install --user --name daniela-tfg-notebooks --display-name "Python (daniela-tfg-notebooks)"
```

Lanza Jupyter Lab:

```bash
jupyter lab
```

Abre:

- `notebooks/01_fuentes_y_contexto.ipynb`

## Ejecución reproducible por terminal

Para ejecutar el primer notebook completo sin interfaz gráfica:

```bash
MPLBACKEND=Agg python -m jupyter nbconvert \
  --to notebook \
  --execute notebooks/01_fuentes_y_contexto.ipynb \
  --output 01_fuentes_y_contexto.executed.ipynb \
  --output-dir /tmp
```

Ese comando debe:

- completar la ejecución sin error
- generar `/tmp/01_fuentes_y_contexto.executed.ipynb`
- crear `data/tfg.db` con el checkpoint inicial

## Checks rápidos

Validación sintáctica de las utilidades:

```bash
python -m py_compile notebooks/utils.py
```

Validación del entorno instalado:

```bash
python -m pip check
```

Comprobación del checkpoint generado por el notebook 01:

```bash
python - <<'PY'
import sqlite3
from pathlib import Path

db = Path("data/tfg.db")
print({"db_exists": db.exists(), "db_path": str(db.resolve())})

if db.exists():
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    cur.execute(
        """
        select notebook_key, artifact_name, count(*)
        from notebook_artifacts
        group by notebook_key, artifact_name
        order by notebook_key, artifact_name
        """
    )
    print(cur.fetchall())
    conn.close()
PY
```

La salida esperada tras ejecutar el notebook 01 es:

```text
[('01_fuentes_y_contexto', 'contexto_inicial', 1)]
```

## Contrato canonico del bloque 01-06

El bloque principal del TFG trabaja con una unica ventana oficial:

- `TRAINING_START=2024-01-01`
- `TRAINING_END=2026-04-06`

Las series `P48` de ESIOS se tratan como series trimestrales de energia y se
convierten a un equivalente horario comparable antes de persistirse en
`value_mw`. Las series `real` y `forecast_oficial` mantienen una agregacion
horaria por media de potencia.
