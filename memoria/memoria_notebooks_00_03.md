# Memoria tecnica del bloque inicial del TFG (notebooks 01-03)

## Nota preliminar sobre la numeracion

En el repositorio no existe un notebook `00`. La secuencia real del trabajo comienza en `01_fuentes_y_contexto.ipynb`. Por tanto, cuando en esta memoria se habla del bloque `00-03`, en realidad se esta documentando el tramo inicial efectivo formado por los notebooks `01`, `02` y `03`, que son los que fijan el contrato metodologico, la limpieza reproducible y la descripcion formal del dataset antes de entrar en el analisis temporal.

Esta aclaracion es importante de cara a la defensa oral porque evita una inconsistencia formal entre la memoria y los anexos. No hay un cuaderno perdido ni una laguna de trabajo: simplemente la numeracion operativa del proyecto arranca en `01`.

## 1. Vision global del bloque inicial

El bloque inicial del TFG tiene una funcion estructural. No busca todavia maximizar rendimiento predictivo ni comparar modelos complejos, sino construir un fundamento metodologico defendible sobre el que el resto del trabajo pueda apoyarse sin arrastrar errores de contrato, de limpieza o de interpretacion.

El papel de cada notebook puede resumirse asi:

- `01_fuentes_y_contexto.ipynb`: fija el marco del estudio, las fuentes, la ventana temporal oficial, la logica ex-ante y el contrato de persistencia.
- `02_limpieza_y_estandarizacion.ipynb`: transforma la ingesta real en un checkpoint limpio, horario, auditado y metodologicamente coherente.
- `03_descripcion_datos.ipynb`: convierte esa salida limpia en una lectura descriptiva formal, cuantificada e interpretable, identificando cobertura, faltantes, escalas y limitaciones antes del notebook temporal.

Despues del saneamiento ejecutado en esta revision, el bloque inicial queda fijado sobre estas decisiones canonicas:

- ventana oficial del estudio: `2024-01-01` a `2026-04-06`
- timezone fuente de verdad: `Europe/Madrid`
- enfoque semantico: forecasting ex-ante
- politica sobre `P48`: conservarla como baseline institucional, pero tratarla segun su magnitud real de origen

Esta ultima decision merece una explicacion especial porque ha sido el cambio metodologico mas importante de la correccion del bloque inicial. En la API de ESIOS, las series `real` y `forecast_oficial` aparecen declaradas como potencia, mientras que las series `P48` aparecen declaradas como energia con resolucion de 15 minutos. Si se promedian ingenuamente sus cuatro cuartos horarios como si fuesen potencia, se produce una subescala artificial. El resultado no es un simple matiz numerico: altera la comparabilidad, sesga la descripcion de datos y distorsiona la lectura del baseline institucional.

Tras la correccion, `P48` ya no se resume por media ingenua. Primero se respeta su semantica de origen y despues se reconstruye un equivalente horario comparable, que es el valor que finalmente se persiste como `value_mw`. Con ello se mantiene la interfaz del pipeline, pero cambia su significado metodologico: la columna sigue llamandose igual por compatibilidad, aunque ahora representa una magnitud coherente y defendible.

## 2. Notebook 01: Fuentes y contexto

### 2.1. Objetivo del notebook

El notebook `01` tiene como finalidad definir el contrato de partida del TFG. Este contrato no es un detalle administrativo, sino una pieza metodologica central. En un trabajo de forecasting ex-ante, los resultados solo son defendibles si antes se ha establecido con precision:

- que variables entran en el estudio,
- con que rol entra cada fuente,
- cual es la ventana temporal oficial,
- que significa exactamente cada familia de serie,
- y de que forma se va a encadenar el resto del pipeline.

Sin este primer cuaderno, el trabajo correria el riesgo de convertirse en una sucesion de notebooks tecnicamente ejecutables pero metodologicamente debiles.

### 2.2. Contenido desarrollado

En este notebook se fijan los siguientes elementos:

1. El problema de investigacion.

Se delimita el TFG como un estudio de forecasting energetico peninsular centrado en tres magnitudes agregadas del sistema:

- produccion solar fotovoltaica peninsular,
- produccion eolica peninsular,
- demanda electrica peninsular.

2. Las fuentes de datos.

Se establecen tres fuentes diferenciadas:

- ESIOS, como fuente de series objetivo y benchmarks oficiales.
- Open-Meteo, como fuente de predictores meteorologicos ex-ante con `run` reproducible.
- OMIE, reservado para una fase posterior del trabajo relacionada con demanda residual y precio, pero no integrado todavia en el bloque principal de modelado base.

3. La ventana temporal del estudio.

Tras el saneamiento, el notebook `01` fija ya de forma consistente la ventana oficial:

- `TRAINING_START = 2024-01-01`
- `TRAINING_END = 2026-04-06`

Esta ventana queda alineada con `.env`, con `.env.example`, con `README.md` y con el checkpoint persistido en SQLite. Esa alineacion era imprescindible porque antes coexistian referencias contradictorias a `2021-2026` y `2024-2026`.

4. La semantica ex-ante.

El notebook deja claro que el proyecto no trabaja con una logica puramente descriptiva de series historicas, sino con una logica ex-ante. Por eso distingue desde el inicio:

- verdad observada,
- forecast oficial,
- programa `P48`,
- y `issue_time` o tiempo de disponibilidad de la informacion.

Esta distincion es la que despues permite construir datasets de modelado sin fugas de informacion.

5. La persistencia del contexto.

El cuaderno persiste el artefacto `contexto_inicial` en SQLite. Ese artefacto no es decorativo: sirve para que el notebook `02` lea de forma contractual el arranque del trabajo y no tome decisiones temporales por su cuenta.

### 2.3. Justificacion metodologica

La aportacion principal del notebook `01` no es numerica, sino conceptual. Su valor esta en convertir supuestos que muchas veces quedan implícitos en un contrato explicito y reutilizable.

Esto es especialmente importante en cuatro frentes:

- evita ambiguedades temporales, sobre todo en una serie peninsular con hora civil y cambios de horario;
- fija desde el principio la naturaleza ex-ante de los futuros benchmarks;
- documenta el papel diferenciado de cada fuente;
- y permite que el resto de notebooks no “reinvente” el proyecto en cada paso.

Ademas, tras la correccion, este notebook ya no presenta `P48` como si fuese automaticamente comparable a forecast y real sin mediacion metodologica. La fuente sigue siendo la misma, pero ahora se explicita que `forecast_oficial` llega en potencia y `P48` en energia trimestral, y que la comparabilidad horaria se resolvera de forma controlada en el notebook `02`.

### 2.4. Resultado obtenido

El artefacto persistido `contexto_inicial` refleja ya la ventana correcta `2024-01-01 -> 2026-04-06`. Esto deja al notebook `02` una base contractual consistente y elimina la desalineacion que existia en la version anterior del proyecto.

### 2.5. Conexion con el notebook 02

La salida natural de `01` es el notebook de limpieza. El punto de enlace no es solo narrativo, sino operativo:

- `02` exige la existencia del checkpoint `contexto_inicial`,
- lee de el la ventana oficial,
- comprueba que coincide con la configuracion activa,
- y solo entonces calcula la ventana real de descarga.

Por tanto, `01` no se limita a “explicar” el trabajo: lo condiciona tecnicamente.

## 3. Notebook 02: Limpieza y estandarizacion

### 3.1. Objetivo del notebook

El notebook `02` es el punto donde el proyecto abandona los ejemplos de arranque y pasa a trabajar con una ingesta real. Su objetivo no es solo limpiar datos, sino hacerlo de forma reproducible, auditable y coherente con la semantica ex-ante establecida en el notebook anterior.

La idea central es convertir fuentes heterogeneas en un contrato horario comun que pueda alimentar tanto la descripcion de datos como el modelado posterior.

### 3.2. Logica de partida

Este cuaderno ya no fija por si mismo la ventana temporal. Tras la correccion, realiza el siguiente procedimiento:

1. Lee `contexto_inicial`.
2. Extrae de ahi `training_start` y `training_end`.
3. Comprueba que coinciden con la configuracion activa del entorno.
4. A partir de esa ventana oficial, deriva una ventana operativa de descarga suficientemente reciente para mantener el flujo ejecutable.

Con esto se corrige una debilidad importante de la version previa: antes el notebook `02` comprobaba que el checkpoint anterior existia, pero no usaba realmente su contrato temporal como fuente de verdad.

### 3.3. Proceso de ingesta

Se descargan dos grandes bloques de informacion:

- energia desde ESIOS,
- meteorologia desde Open-Meteo.

Para energia se extraen nueve series:

- tres observadas (`real`),
- tres `forecast_oficial`,
- tres `P48`.

Para meteorologia se trabaja con doce puntos peninsulares y con un `run_time_utc` operativo diario a `00:00` UTC, lo que deja una estructura limpia, estable y ex-ante.

Las descargas se cachean en `data/checkpoints/ingesta_real_<ventana>`, lo que aporta reproducibilidad y evita depender innecesariamente de nuevas peticiones a API en cada reejecucion.

### 3.4. Reglas de limpieza aplicadas

El notebook aplica una secuencia de transformaciones que puede defenderse de forma clara:

1. Normalizacion temporal.

Todos los timestamps se normalizan a UTC y se conserva la vista peninsular para lectura academica.

2. Deduplicacion.

Se eliminan duplicados logicos exactos para evitar multiplicar observaciones equivalentes.

3. Conversion de tipos.

Las magnitudes numericas se transforman a `float`.

4. Estandarizacion horaria.

Aqui se concentra la correccion metodologica mas relevante del bloque:

- las series `real` y `forecast_oficial`, al estar declaradas en potencia, se agregan por media horaria;
- las series `P48`, al estar declaradas en energia trimestral, se convierten primero a equivalente horario comparable y solo entonces se persisten como `value_mw`.

5. Sintesis meteorologica peninsular.

La meteorologia por punto se mantiene y, ademas, se genera una serie peninsular agregada mediante ponderacion por coseno de latitud.

### 3.5. Correccion metodologica de P48

Esta parte debe explicarse con especial cuidado en la defensa oral.

#### Problema detectado

La API de ESIOS devuelve `P48` con magnitud declarada de energia. En la version previa del pipeline se estaban promediando sus cuatro observaciones cuartohorarias como si fuesen potencia. Eso introducia una reduccion artificial de escala.

La evidencia cuantitativa de esa incoherencia fue clara:

- la demanda `P48` quedaba sistematicamente en torno a una cuarta parte del forecast oficial,
- lo mismo ocurria en eolica,
- y en solar aparecia una distorsion similar, aunque con mas ruido debido a la propia naturaleza de la serie.

#### Solucion adoptada

Se decidio conservar `P48`, porque es un baseline institucional relevante, pero corregir su tratamiento:

- se persiste la magnitud fuente (`Potencia` o `Energia`),
- se persiste la resolucion original,
- se persiste la regla de conversion horaria,
- y se transforma `P48` desde energia trimestral a equivalente horario comparable.

De este modo, el pipeline sigue ofreciendo una columna `value_mw`, pero su significado deja de ser ambiguo.

#### Evidencia tras la correccion

La auditoria energetica persistida en el artefacto limpio deja ya una trazabilidad explicita por serie. Algunos ejemplos:

- `demand_forecast`: magnitud fuente `Potencia`, resolucion `15`, regla `mean_quarter_hour_power_samples`, unidad comparable `MW`.
- `demand_p48`: magnitud fuente `Energia`, resolucion `15`, regla `sum_quarter_hour_energy_to_hourly_average_power_equivalent`, unidad comparable `MW`.
- `demand_real_peninsular`: magnitud fuente `Potencia`, resolucion `5`, regla `mean_subhourly_power_samples`, unidad comparable `MW`.

Ademas, la comparacion media `P48 / forecast` deja de quedar artificialmente cerca de `0.25` y pasa a situarse en el mismo orden de magnitud:

- solar: `1.088`
- eolica: `0.981`
- demanda: `1.000`

Estos valores no implican que `P48` y forecast oficial sean equivalentes ni intercambiables. Lo que indican es algo mas basico y mas importante: que ambos estan ya en una escala horaria comparable, de modo que cualquier diferencia restante puede interpretarse como diferencia operativa real y no como artefacto de limpieza.

### 3.6. Politica sobre parciales de `solar_pv_p48`

Otro punto metodologico clave es el tratamiento de las horas parciales de `solar_pv_p48`.

La solucion final evita dos errores simetricos:

- corregir demasiado y fabricar un dato que no existe,
- o aceptar como hora completa una hora claramente incompleta.

La politica adoptada es la siguiente:

- si una hora parcial cae en una franja de noche segura (`21, 22, 23, 0, 1, 2, 3, 4, 5, 6` hora peninsular) y los valores por cuarto horario son bajos (`max <= 20`), se imputa `0`;
- si el parcial coincide con el borde de ventana, se contabiliza aparte como truncamiento operativo y no como fallo duro;
- en cualquier otro caso, el parcial se considera incidencia real de calidad.

Esta regla esta justificada porque en las horas nocturnas o practicamente nocturnas la generacion solar agregada peninsular deberia ser nula o muy cercana a cero. Por tanto, la imputacion es minima, conservadora y fisicamente interpretable.

### 3.7. Resultado final del notebook 02

El artefacto `salida_limpia_final_estandarizacion` queda reconstruido y persistido con metadatos enriquecidos. Los indicadores mas relevantes despues de la correccion son:

- `filas energia con n_raw_rows inesperado = 0`
- `filas energia solar_p48 imputadas a cero por parcial nocturno = 324`
- `filas energia parciales toleradas por borde de ventana = 8`
- `filas energia con magnitud fuente inesperada = 0`
- `filas energia con resolucion fuente inesperada = 0`

Estos resultados son muy importantes para la defensa:

- no solo indican que el notebook funciona,
- sino que muestran que la limpieza final no oculta inconsistencias semanticas,
- y que la parte potencialmente delicada de `P48` queda controlada y documentada.

### 3.8. Conexion con el notebook 03

El notebook `02` entrega al notebook `03` tres cosas esenciales:

- las tablas limpias,
- la auditoria de semantica energetica,
- y el bloque de metadatos de limpieza.

Esto permite que la descripcion de datos posterior no se limite a mostrar estadisticos, sino que interprete esas magnitudes sabiendo ya que `P48` ha sido transformada correctamente.

## 4. Notebook 03: Descripcion de datos

### 4.1. Objetivo del notebook

El notebook `03` tiene por objetivo convertir la salida limpia en una lectura descriptiva formal. No entrena modelos ni toma todavia decisiones de seleccion de features, pero deja planteadas las preguntas correctas antes del analisis temporal:

- que cobertura tienen realmente las tablas,
- cuantas horas comparten,
- donde aparecen faltantes,
- que escalas y distribuciones tienen las variables,
- y que limitaciones deben mantenerse explicitas.

### 4.2. Estructura del analisis descriptivo

El cuaderno trabaja sobre cuatro niveles:

1. Inventario de tablas.

Se documenta la existencia de:

- `series_clean_hourly`
- `weather_clean_hourly`
- `weather_peninsular_hourly`
- `dataset_horario_descriptivo`

2. Catalogo de variables.

El catalogo energetico ya no se limita a `Serie`, `Target`, `Familia` y `value_mw`. Ahora incluye tambien:

- `source_magnitude`
- `source_resolution_minutes`
- `hourly_conversion_rule`
- `comparable_unit`
- `aggregation_rule`

Esto fortalece mucho la defensa oral, porque permite explicar no solo que columnas existen, sino por que una magnitud es interpretable.

3. Cobertura temporal y faltantes.

Se distingue expresamente entre:

- union temporal,
- interseccion entre energia y meteorologia,
- e interseccion estricta entre todas las series energeticas y la meteorologia.

4. Estadistica descriptiva e interpretacion.

Se calculan tablas de estadisticos, chequeos manuales y lecturas generales del dataset.

### 4.3. Cobertura temporal observada

Uno de los resultados mas importantes del notebook es que el dataset ancho en union temporal no coincide con el soporte comun estricto:

- filas en `dataset_horario_descriptivo`: `19849`
- horas comunes entre todas las energias y la meteorologia: `18426`

Esta diferencia es metodologicamente relevante. Significa que:

- el dataset ancho es util para lectura general,
- pero no todas las horas permiten comparar simultaneamente todas las variables,
- y por eso el notebook `04` y el `05` deben distinguir entre union temporal y soporte comun real.

### 4.4. Lectura correcta de las magnitudes energeticas

Antes de la correccion, una de las conclusiones descriptivas era que las series `P48` quedaban claramente por debajo del forecast y de la serie observada. Esa lectura ya no es defendible porque mezclaba una realidad operativa con un error de escala.

Tras la correccion, la conclusion pasa a ser otra:

- las mayores escalas medias siguen correspondiendo a demanda real y demanda forecast, como es natural por el propio orden de magnitud del sistema;
- pero las series `P48` quedan ahora en el mismo orden de magnitud que su forecast oficial correspondiente.

La lectura general persistida en el artefacto `descripcion_general_dataset` lo resume asi:

- solar: ratio medio `P48/forecast = 1.088`
- eolica: ratio medio `P48/forecast = 0.981`
- demanda: ratio medio `P48/forecast = 1.000`

Esto no implica identidad entre ambas familias. Lo que implica es que la diferencia entre ellas puede interpretarse ya como diferencia operativa y no como artefacto de preprocesado.

### 4.5. Chequeos manuales y trazabilidad

El notebook incluye chequeos manuales concebidos para la defensa:

- suma manual de forecasts en una fila integrada completa,
- media de temperatura en puntos de control,
- maximo de viento en puntos de control,
- y control del orden de magnitud `P48/forecast`.

Este enfoque es valioso porque reduce la dependencia de una “caja negra” computacional. No basta con decir que el notebook calcula estadisticos: se demuestra que esos estadisticos pueden reconstruirse y verificarse.

### 4.6. Faltantes y principal cuello de botella

El principal problema estructural del bloque descriptivo sigue concentrandose en `solar_pv_p48_mw`, que presenta:

- `1421` faltantes,
- equivalentes al `7.16%` del total del dataset ancho.

Esta observacion no invalida el bloque. Lo que hace es anticipar una condicion importante para el modelado posterior:

- no todo el soporte temporal es plenamente comun,
- y la alineacion final del dataset debera tratar este cuello de botella con cuidado.

### 4.7. Resultado final del notebook 03

El artefacto `descripcion_general_dataset` queda persistido con:

- inventario de tablas,
- catalogo de variables,
- auditoria energetica heredada,
- resumenes de cobertura,
- faltantes,
- estadisticos descriptivos,
- y lecturas generales del dataset.

En otras palabras, el notebook no solo “mira” el dataset. Lo formaliza como objeto de estudio y deja explicitas sus condiciones de uso.

### 4.8. Conexion con el notebook 04

El notebook `03` prepara el salto natural hacia el analisis temporal:

- ya se sabe que las series estan limpias,
- ya se sabe que `P48` esta en escala comparable,
- ya se sabe que la union temporal no coincide con la interseccion estricta,
- y ya se han identificado las variables con mayor tension de cobertura.

Esto permite que el notebook `04` entre directamente en patrones por hora, mes, estacion y tipo de dia sin volver a discutir la validez basica del dato.

## 5. Conclusiones parciales del bloque 01-03

Hasta el notebook `03` inclusive, el trabajo permite defender con solidez las siguientes conclusiones parciales:

1. El contrato del estudio ha quedado fijado y alineado.

La ventana oficial `2024-01-01 -> 2026-04-06` ya no presenta contradicciones entre notebooks, entorno y documentacion.

2. La logica ex-ante esta explicitada desde el inicio.

Esto es fundamental para evitar fugas de informacion en los bloques posteriores.

3. La limpieza ya no introduce una distorsion estructural en `P48`.

La principal debilidad metodologica del bloque inicial ha sido corregida.

4. La salida limpia es defendible y auditable.

Las validaciones del notebook `02` muestran ausencia de inconsistencias duras en magnitud y resolucion fuente, y dejan separado lo que es problema de calidad real de lo que es borde de ventana o imputacion fisicamente razonable.

5. La descripcion de datos ya no confunde escala con significado.

El notebook `03` distingue entre diferencias operativas reales y artefactos de preprocesado.

6. El bloque inicial forma ya una base coherente para continuar.

No significa que no existan limitaciones. Existen, y se documentan. Pero precisamente por eso el bloque es mas solido: las limitaciones no se esconden, se explicitan y se integran en el diseño posterior del pipeline.

## 6. Elementos recomendados para incluir en el documento principal

Los notebooks completos iran como anexos, por lo que la memoria principal no debe copiar salidas indiscriminadamente. Conviene seleccionar solo las tablas y figuras que mejor justifiquen decisiones metodologicas o resultados clave.

### 6.1. Tabla recomendada: fuentes y rol metodologico

Elemento sugerido:

- tabla de fuentes principales del notebook `01`

Por que merece la pena incluirla:

- resume en una sola vista el papel de ESIOS, Open-Meteo y OMIE;
- ayuda a explicar que no todas las fuentes cumplen la misma funcion;
- y refuerza la idea de que el TFG esta diseñado desde criterios metodologicos, no desde acumulacion de datos.

Donde encaja mejor:

- capitulo de datos y fuentes

Que idea ayuda a defender:

- que la seleccion de fuentes responde a una arquitectura ex-ante coherente.

### 6.2. Tabla recomendada: contrato temporal y de semantica

Elemento sugerido:

- tabla del notebook `01` con el contrato temporal por fuente

Por que merece la pena incluirla:

- deja muy claro que la hora civil peninsular y la semantica ex-ante no son detalles secundarios;
- muestra que las fuentes tienen resoluciones y riesgos distintos;
- y permite justificar por que la limpieza posterior no podia ser uniforme para todas las series.

Donde encaja mejor:

- seccion metodologica inicial

Que idea ayuda a defender:

- que la comparabilidad posterior se apoya en un contrato previo y no en decisiones improvisadas.

### 6.3. Tabla recomendada: auditoria de semantica energetica

Elemento sugerido:

- tabla `energy_semantics_audit` del notebook `02`

Por que merece la pena incluirla:

- es la evidencia mas compacta y mas fuerte de la correccion de `P48`;
- permite mostrar de manera inmediata que `real` y `forecast_oficial` vienen en potencia, mientras que `P48` viene en energia;
- y documenta la regla exacta de conversion horaria aplicada.

Donde encaja mejor:

- seccion de limpieza y estandarizacion

Que idea ayuda a defender:

- que el tratamiento de `P48` no es arbitrario, sino consecuencia de la semantica declarada por la propia fuente.

### 6.4. Tabla recomendada: validaciones del notebook 02

Elemento sugerido:

- tabla de validaciones visibles del notebook `02`

Por que merece la pena incluirla:

- muestra que la limpieza no se limita a “pasar el código”;
- cuantifica imputaciones, bordes de ventana y ausencia de inconsistencias duras;
- y da respaldo a la afirmacion de que el dataset limpio es utilizable.

Donde encaja mejor:

- final de la seccion de preprocesado

Que idea ayuda a defender:

- que la salida limpia es robusta y no esta construida sobre supuestos ocultos.

### 6.5. Figura recomendada: cobertura temporal efectiva

Elemento sugerido:

- figura del notebook `03` sobre cobertura temporal de tablas limpias

Por que merece la pena incluirla:

- visualiza de forma inmediata la diferencia entre cobertura por tabla y soporte comun;
- es mucho mas intuitiva que una explicacion solo textual;
- y ayuda a justificar por que en notebooks posteriores se habla de union temporal frente a interseccion.

Donde encaja mejor:

- seccion descriptiva del dataset

Que idea ayuda a defender:

- que la comparabilidad total entre variables no puede asumirse por defecto.

### 6.6. Tabla recomendada: lecturas generales del dataset

Elemento sugerido:

- tabla `general_readings` del notebook `03`

Por que merece la pena incluirla:

- sintetiza el bloque descriptivo en mensajes claros y defendibles;
- incluye ya la lectura corregida de `P48`;
- y conecta directamente con decisiones que se toman en el notebook `04` y `05`.

Donde encaja mejor:

- final del capitulo descriptivo, como puente hacia analisis temporal y modelado

Que idea ayuda a defender:

- que las conclusiones del bloque descriptivo no son ornamentales, sino operativas.

### 6.7. Tabla recomendada: principal variable con faltantes estructurales

Elemento sugerido:

- fragmento del resumen de faltantes del notebook `03`, centrado en `solar_pv_p48_mw`

Por que merece la pena incluirla:

- identifica de forma precisa el principal cuello de botella de cobertura;
- permite justificar futuras decisiones de recorte o alineacion;
- y transmite honestidad metodologica.

Donde encaja mejor:

- subseccion de limitaciones del dataset

Que idea ayuda a defender:

- que el trabajo no oculta restricciones reales de los datos.

## 7. Cierre

El bloque inicial del TFG queda ya en un estado defendible y metodologicamente consistente. El notebook `01` fija un contrato claro; el `02` lo traduce a una limpieza real y auditada; y el `03` transforma esa salida en una descripcion cuantitativa interpretable.

La correccion de la semantica `P48` ha sido el punto decisivo del saneamiento, porque afecta a la comparabilidad, a la lectura descriptiva y al valor de los baselines institucionales posteriores. Una vez resuelta, el trabajo deja de apoyarse en una base fragil y pasa a formar un bloque inicial coherente, trazable y utilizable para continuar con seguridad en los notebooks siguientes.
