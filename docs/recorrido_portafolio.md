# Recorrido del proyecto: mantenimiento predictivo en bombas petroleras

> **Pregunta guía:** ¿Podemos anticipar qué equipos tienen riesgo de fallar en los próximos 7 días y priorizar las intervenciones de mantenimiento?

Este documento es una bitácora didáctica. La idea no es solo mostrar el resultado final, sino explicar **cómo se aborda el problema**, **qué se hace en cada etapa** y **por qué**. Está pensado como material de portafolio y aprendizaje.

---

## 1. El problema en lenguaje simple

Imaginá una flota de bombas en un yacimiento. Cada bomba tiene sensores (temperatura, vibración, presión, corriente, caudal). Algunas se van desgastando; otras fallan de golpe. El mantenimiento tiene dos males:

- **Llegar tarde:** la bomba se rompe, hay parada, costo y urgencia.
- **Llegar demasiado temprano:** se interviene una bomba sana y se gasta tiempo/dinero sin necesidad.

El objetivo no es “adivinar el futuro” con magia. Es **estimar riesgo con evidencia** para que mantenimiento pueda priorizar mejor: primero lo más riesgoso y más importante.

---

## 2. Mapa del recorrido

| Etapa | Pregunta que responde | Estado |
|---|---|---|
| 0. Enmarcado | ¿Qué decisión queremos mejorar? | Completa |
| 1. Datos | ¿Con qué información vamos a trabajar? | Completa |
| 2. Simulación | ¿Cómo generamos datos realistas y reproducibles? | Completa |
| 3. Validación de datos | ¿Los datos tienen sentido físico y son aprendibles? | Completa |
| 4. EDA | ¿Qué patrones aparecen antes de una falla? | Completa |
| 5. Features | ¿Cómo convertimos señales crudas en señales útiles? | Completa |
| 6. Modelo | ¿Podemos estimar riesgo a 7 días con evaluación honesta? | Completa |
| 7. Explicabilidad | ¿Por qué el modelo marca riesgo en un equipo? | Completa |
| 8. Dashboard | ¿Cómo lo ve una persona de mantenimiento? | Completa |

---

## 3. Etapa 0 — Enmarcado

### Qué hicimos
Definimos la pregunta de negocio, las variables necesarias y el entregable final.

### Por qué importa
Sin una pregunta clara, un proyecto de datos se convierte en “hacer gráficos porque sí”. Acá la decisión es concreta: **priorizar intervenciones en los próximos 7 días**.

### Analogía
Es como ir al médico: antes de pedir estudios, hay que saber qué pregunta queremos responder. No es lo mismo “¿tengo algo?” que “¿qué tan probable es que tenga este problema en la próxima semana?”.

---

## 4. Etapa 1 — Referencias y diseño de datos

### Qué hicimos
Revisamos datasets públicos de mantenimiento predictivo para entender cómo se ven datos reales:

- **NASA C-MAPSS:** motores con degradación hasta falla; enseña trayectorias y variabilidad entre unidades.
- **MetroPT-3:** compresor real de metro; enseña precursores reales y pocas fallas.
- **AI4I 2020:** dataset sintético con reglas claras; enseña taxonomía de fallas, pero también el riesgo de que un modelo “haga trampa” si las etiquetas son demasiado obvias.

### Por qué importa
Los datos sintéticos son útiles para aprender y para portfolio, pero solo si imitan problemas reales: ruido, faltantes, contexto operativo, mantenimiento y fallas difíciles.

### Analogía
Antes de construir una maqueta de avión, mirás aviones reales. La maqueta no vuela igual, pero te sirve para entender la forma, las piezas y los errores comunes.

---

## 5. Etapa 2 — Simulación de la flota

### Qué hicimos
Construimos un simulador reproducible (`seed=20260101`) con:

- **60 equipos**.
- **12 meses** de datos.
- **1 medición por hora**.
- Sensores: temperatura, vibración, presión, corriente, caudal.
- Contexto: horas de operación, tipo de bomba, sitio, criticidad.
- Mantenimiento preventivo y correctivo.
- Fallas con degradación progresiva y un porcentaje de fallas súbitas sin precursor claro.

### Por qué importa
Si generáramos fallas al azar, el modelo aprendería ruido. En cambio, simulamos un **desgaste latente**: una variable interna que no vemos directamente, pero que empuja los sensores.

### Analogía
El desgaste es como la salud de una persona. No vemos “la salud” como un número en la frente, pero vemos señales: fiebre, cansancio, presión. Los sensores son esas señales.

### Decisiones importantes

- **Separar tablas:** activos, lecturas, eventos de mantenimiento y fallas. Es la forma en que suelen llegar datos reales.
- **Mantenimiento parcial:** un mantenimiento preventivo mejora, pero no deja todo como nuevo, y no afecta igual a todos los modos de falla.
- **Fallas súbitas:** una parte de la flota falla sin aviso claro. Esto pone un techo honesto al modelo.
- **Etiquetas hacia adelante:** `failure_in_7d` vale 1 solo en la ventana previa a la falla. Así la etiqueta representa una alerta útil, no una autopsia.

---

## 6. Etapa 3 — Validación de los datos generados

### Qué hicimos
Antes de modelar, revisamos que el dataset tuviera sentido.

### Resultado verificado (corrida seed 20260101)

- 525.600 filas (60 equipos × 8.760 horas).
- 1,56% de valores faltantes.
- 0 claves duplicadas (`equipment_id`, `timestamp`).
- 95 fallas en 55 equipos.
- 95,8% de fallas con precursor detectable al menos 7 días antes.
- 3,04% de filas positivas para `failure_in_7d`.
- Lead time mediano: 864 horas.

### Por qué importa
Modelar datos malos es como cocinar con ingredientes vencidos: la receta puede ser buena, pero el plato sale mal. Validar primero evita confiar en un modelo construido sobre basura.

### Analogía
Es el control de calidad antes de mandar un producto a la góndola. No preguntamos “¿se vende lindo?”, preguntamos “¿está bien hecho?”.

---

## 7. Etapa 4 — EDA (completa)

El EDA es la etapa donde miramos los datos con lupa, pero sin apurarnos a modelar.

### Analogía general
Si el dataset fuera un paciente, el EDA es la primera consulta: tomamos signos vitales, miramos historial, preguntamos síntomas y buscamos patrones. Todavía no recetamos.

### 7.1 Carga e inspección inicial

**Qué vamos a hacer:** cargar las 4 tablas en Colab y revisar filas, columnas, tipos y tamaño.

**Por qué:** antes de analizar, hay que confirmar que abrimos bien el cuaderno correcto. Un error común es analizar la tabla equivocada o con tipos mal interpretados.

**Qué esperamos observar:**
- `dim_equipment`: 60 filas, una por equipo.
- `fact_sensor_readings`: ~525k filas, una por equipo-hora.
- `fact_maintenance_events`: eventos preventivos/correctivos.
- `fact_failures`: 95 fallas.

**Resultado observado:**

- `dim_equipment`: 60 filas, 10 columnas, 0,02 MB.
- `fact_sensor_readings`: 525.600 filas, 11 columnas, 61,65 MB.
- `fact_maintenance_events`: 224 filas, 8 columnas.
- `fact_failures`: 95 filas, 10 columnas.
- `timestamp` se leyó correctamente como fecha/hora; los sensores como `float64`.

### 7.2 Calidad de datos

**Qué vamos a hacer:** revisar faltantes, duplicados, rangos físicos y cobertura temporal.

**Por qué:** un sensor puede tener huecos, valores imposibles o saltos. Si no lo vemos, el modelo puede aprender artefactos.

**Analogía:** es revisar si el termómetro está roto antes de decir que el paciente tiene fiebre.

**Resultado observado:**

- Faltantes: ~1,56% en cada sensor; `operating_hours` sin faltantes.
- Duplicados por `(equipment_id, timestamp)`: 0.
- Sensores no negativos. Hay colas largas esperables en temperatura/vibración (picos y equipos muy degradados).
- Los ceros en corriente y caudal aparecen porque el equipo puede estar detenido, no porque falte información.

### 7.3 Distribución de fallas

**Qué vamos a hacer:** contar fallas por tipo, por equipo y por tiempo.

**Por qué:** si un tipo de falla domina todo, el modelo puede volverse “miopía”: aprende bien ese caso y mal los demás.

**Analogía:** si en una escuela solo evaluás matemáticas, no sabés cómo le va al alumno en las otras materias.

**Resultado observado:**

Distribución de fallas por tipo:

| Tipo | Fallas | Downtime (h) | Costo USD |
|---|---:|---:|---:|
| Bearing wear | 27 | 1.078 | 201.543 |
| Mechanical looseness | 17 | 567 | 107.210 |
| Lubrication failure | 15 | 334 | 73.352 |
| Overheating | 15 | 292 | 53.922 |
| Motor degradation | 12 | 539 | 171.724 |
| Seal leak | 5 | 83 | 17.838 |
| Sudden electrical failure | 4 | 75 | 20.581 |

Lectura didáctica: fallas más frecuentes no son necesariamente las más costosas. Por ejemplo, motor degradation tiene menos fallas que overheating, pero casi el triple de costo total. Para priorizar, el riesgo debe combinar probabilidad e impacto.

### 7.4 Señales antes de la falla

**Qué vamos a hacer:** comparar el comportamiento de sensores en ventanas sanas vs. ventanas cercanas a falla.

**Por qué:** acá buscamos la “huella” de cada modo de falla. Por ejemplo, desgaste de rodamiento suele empujar vibración; sobrecalentamiento empuja temperatura.

**Analogía:** no es lo mismo un auto que vibra al frenar que uno que calienta en subida. El síntoma orienta la causa.

**Resultado observado:**

Promedios de las 48 h previas a falla vs. filas sin etiqueta de riesgo:

| Sensor | Media pre-falla | Media sana | Δ | Δ en z |
|---|---:|---:|---:|---:|
| vibration | 10,44 | 6,15 | +4,29 | +1,16 |
| temperature | 79,07 | 73,73 | +5,34 | +0,57 |
| pressure | 11,92 | 12,20 | -0,28 | -0,45 |
| motor_current | 48,73 | 46,01 | +2,72 | +0,40 |
| flow_rate | 92,71 | 95,02 | -2,31 | -0,18 |

Lectura: la vibración y la temperatura suben antes de fallar; presión y caudal tienden a bajar. El efecto de caudal es más débil, así que probablemente necesitemos mirar **tendencias y variabilidad**, no solo promedios.

### 7.5 El contexto operativo (la trampa clásica)

**Qué vamos a hacer:** mirar sensores junto con carga/operación.

**Por qué:** una bomba trabajando a pleno puede estar más caliente que una bomba al ralentí, sin estar fallando. Si comparamos temperaturas crudas sin contexto, confundimos “trabaja mucho” con “está enferma”.

**Analogía:** después de correr, tu corazón late más rápido. Eso no significa enfermedad; significa contexto.

**Resultado observado:**

- Los scatter muestran nubes anchas: temperatura y corriente no se comparan con una sola línea recta. Hay equipos “normalmente” más calientes o más vibradores que otros.
- El promedio por equipo confirma fuerte variabilidad entre bombas: hay equipos con vibración media ~2,3 y otros ~9,8.

Lectura didáctica: no debemos preguntar “¿esta bomba vibra 10?”. La pregunta correcta es “¿esta bomba está vibrando más de lo normal para **ella**, en este contexto?”.

### 7.6 Primeras hipótesis para features

**Qué vamos a hacer:** convertir hallazgos del EDA en ideas de variables para el modelo.

**Ejemplos esperables:**
- promedio y tendencia reciente de vibración;
- desviación respecto al comportamiento normal del equipo;
- cambios de presión o caudal en ventanas móviles;
- tiempo desde último mantenimiento;
- horas de operación acumuladas.

**Por qué:** el modelo no necesita solo datos; necesita **señales bien formuladas**.

**Analogía:** un detector de humo no mira “el aire en general”, mira cambios específicos que indican humo.

**Resultado observado (ejemplo didáctico en PUMP-001):**

- Calculamos `temperature_z_eq` y `vibration_z_eq`: cuánto se aleja cada lectura del promedio histórico de **esa misma bomba**, medido en desvíos estándar.
- En las primeras 10 filas, `temperature_z_eq` ronda -0,6 a -0,2: valores normales para esa bomba. Si un día sube a +3, no significa "temperatura alta en abstracto", significa "mucho más alta de lo que esta bomba suele tener".

**Hipótesis de features para la etapa 5:**

| Feature | Intuición | Por qué puede ayudar |
|---|---|---|
| Rolling mean/std (24h, 72h, 168h) | "promedio y temblor reciente" | captura tendencia y volatilidad |
| Z-score por equipo | "raro para esta bomba" | normaliza la identidad del activo |
| Delta vs. ventana previa | "cambió rápido" | detecta aceleración de degradación |
| Horas desde último PM | "tiempo desde el último service" | el mantenimiento resetea parcialmente el desgaste |
| Interacciones contexto × sensor | "caliente para esta carga" | evita confundir trabajo duro con falla |
| Conteo/costo de fallas previas | "historial del equipo" | algunos equipos son más problemáticos |

**Criterio importante:** todas estas features se calculan solo con pasado (`t` y antes). Si usamos información de después de `t`, el modelo hace trampa sin que nos demos cuenta (leakage).

### Cierre de la etapa 4 (EDA)

Lo que ya sabemos:

- Los datos están limpios: 0 duplicados, ~1,56% faltantes en sensores, rangos físicamente plausibles.
- Las fallas están repartidas en 7 tipos; el costo no sigue la frecuencia.
- Hay señales pre-falla visibles, sobre todo en vibración y temperatura.
- El contexto importa: una bomba no se compara con "todas", se compara con **ella misma** y con su condición de operación.

Lo que sigue (T5): pasar de señales crudas a features por ventana de tiempo, respetando el orden temporal.

---

## 8. Etapa 5 — Ingeniería de features (T5)

### Qué hicimos

Convertimos las 525.600 filas crudas (equipo × hora) en una tabla de modelado con **41 features**, calculadas todas con información del pasado únicamente:

- **Z-score por equipo** (`vibration_z`, `temperature_z`, `pressure_z`, `flow_rate_z`, `motor_current_z`): cuánto se aleja la lectura de lo normal para **esa** bomba, medido en su propio rango intercuartílico.
- **Ventanas móviles** de 24 h y 168 h por sensor, más el coeficiente de variación del caudal (`flow_cv_24`) para capturar inestabilidad.
- **Tendencia**: `*_delta_24_168` (promedio corto menos promedio largo) y `*_slope_72` (pendiente de las últimas 72 h).
- **Estado de operación**: `is_offline`, `offline_hours_24`, `missing_now`, `missing_rate_24`.
- **Contexto**: `hours_since_maintenance`, `flow_ratio` y `pressure_ratio` contra el nominal del equipo, `load_proxy` (corriente relativa) y dos interacciones (`temp_z_x_load`, `vib_z_x_hours`).
- **Estáticas**: tipo de bomba, sitio, criticidad como rango numérico.

Archivos: `src/pumpguard/features.py`, `scripts/build_features.py`, `tests/test_features.py`. El script escribe `data/processed/features_hourly.parquet`.

### Decisiones importantes

1. **Nada mira al futuro.** Todas las estadísticas son ventanas hacia atrás. Hay un test que cambia los valores después de una hora de corte y verifica que ninguna feature anterior cambie.
2. **La línea base excluye la lectura actual.** El promedio y el rango de referencia se calculan con ventana expandida **desplazada una hora**; si no, cada lectura se compararía consigo misma y todo parecería normal.
3. **Las horas paradas no contaminan los promedios.** Una bomba apagada reporta caudal 0 y vibración 0; esas filas se marcan con `is_offline` y se excluyen de las estadísticas, pero la fila se conserva para que el modelo vea el estado.
4. **Se descarta la primera semana de cada equipo**, el tiempo mínimo para que la línea base sea confiable (168 h). Quedan 515.520 filas.

### Resultado medido (seed 20260101)

| Feature | AUC univariado | Lectura |
|---|---|---|
| `vibration_z` | 0,790 | vibración rara para esa bomba = riesgo |
| `hours_since_maintenance` | 0,789 | mucho tiempo sin service = riesgo |
| `vib_z_x_hours` | 0,787 | interacción: vibración rara en equipo muy usado |
| `temperature_resid` | 0,719 | temperatura por encima de su base |
| `flow_rate_z` / `pressure_z` | 0,34 / 0,35 | bajan antes de la falla (AUC < 0,5) |

3,10% de las filas tienen `failure_in_7d = 1`.

### Por qué importa

- El AUC univariado es solo un ranking de candidatos, no el modelo. Pero confirma que las señales que el EDA mostró a ojo ahora son **números medibles**.
- `hours_since_maintenance` predice casi tanto como la vibración (correlación de Spearman 0,47 entre ambas). Es una advertencia honesta: parte de lo aprendible es el calendario de mantenimiento. En la etapa 6 el modelo tiene que demostrar que **le gana al calendario**, no solo a la vibración.
- Que caudal y presión tengan AUC por debajo de 0,5 es una validación del diseño del simulador: la degradación los hace caer, tal como se especificó.

### Analogía

Es como pasar de mirar la radiografía cruda a mirar la radiografía **comparada con la del mismo paciente de hace un año**. El hueso roto se ve igual, pero el contraste lo hace obvio.

### Nota de proceso

La primera versión descartaba las filas de calentamiento filtrando por z-score nulo. Ese filtro también eliminaba todas las horas paradas (su z-score es nulo a propósito), y el síntoma fue que `is_offline` quedaba en cero. Se corrigió filtrando por posición temporal en lugar de por valor. Lección: cuando una columna "no aparece nunca", el problema suele estar en el filtro anterior.

---

## 9. Etapa 6 — Modelo de riesgo a 7 días (T6)

### Qué hicimos

Convertimos la tabla horaria de features en una tabla de **una foto por equipo-día** (21.480 filas), que es la cadencia real de la decisión: cada mañana, el planner ordena las bombas por riesgo y elige a cuáles inspeccionar. Después entrenamos tres competidores con el mismo **split temporal**:

- **Calendario** (`hours_since_maintenance` solo): el rival honesto, lo que ya se sabe sin telemetría.
- **Regresión logística** con `class_weight="balanced"`: baseline interpretable.
- **LightGBM** con `scale_pos_weight`: modelo principal, captura interacciones y tendencias.

Split: entrenamiento del 8 de enero al 31 de agosto, validación en septiembre-octubre, test en noviembre-diciembre. Las probabilidades se calibran con **Platt scaling** sobre validación, y el umbral de alerta se elige ahí maximizando F1. El bloque de test se usa una sola vez.

Archivos: `src/pumpguard/model.py`, `scripts/train_model.py`, `tests/test_model.py`. El script escribe `data/processed/model_metrics.json` y `data/processed/test_predictions.parquet`.

### Decisiones importantes

1. **Nunca split aleatorio.** Con series temporales, mezclar filas filtra el futuro al entrenamiento. Entrenar con el pasado y testear con el futuro es la única evaluación que se parece a producción.
2. **Una fila por día, no por hora.** Entrenar con las 8.592 horas repetiría la misma falla siete veces por día e inflaría las métricas. La foto diaria alinea datos con decisión y reduce la autocorrelación.
3. **Métricas de decisión.** PR-AUC (clase positiva rara), precisión@5 y recall@5 calculados **día por día**, y Brier para la calibración. La accuracy queda afuera: con 3,39% de positivos, un modelo que dice "nadie falla" acierta el 96,6% y es inútil.
4. **Calibración aparte del ranking.** Un modelo puede rankear bien y mentir en la probabilidad. Platt scaling sobre validación corrige el porcentaje que verá el dashboard sin tocar el orden.

### Resultado medido (test: 3.660 equipos-día, 124 positivos, tasa base 3,39%)

| Modelo | PR-AUC | Lift vs azar | Precisión@5 | Recall@5 | Brier |
|---|---|---|---|---|---|
| Calendario | 0,096 | 2,83× | 0,125 | 0,340 | — |
| Logística | 0,280 | 8,26× | 0,246 | 0,592 | 0,0298 |
| **LightGBM** | **0,657** | **19,39×** | **0,351** | **0,875** | **0,0169** |

Conductores de riesgo principales del modelo (participación en la ganancia): `vibration_ma168` (8,1%), `hours_since_maintenance` (6,4%), `motor_current_ma168` (5,4%), `flow_rate_ma168` (5,4%), `temperature_ma168` (5,0%), `pressure_ma168` (4,7%).

Umbrales de alerta elegidos en validación: logística 0,236; LightGBM 0,282.

### Por qué importa

- **Le gana al calendario, y por mucho**: PR-AUC 0,657 contra 0,096, y recall@5 0,875 contra 0,340. Esa era la pregunta central del proyecto: la telemetría aporta señal que el mantenimiento por calendario no tiene.
- **La lista tiene costo.** Precisión@5 (0,351) es mucho mejor que precisión@10 (0,180): con ~2 fallas por día, ampliar la lista mete ruido. Elegir cuántas bombas revisar es una decisión de gestión, no un detalle técnico.
- **El porcentaje es confiable.** Brier 0,0169 con calibración; el dashboard puede mostrar "riesgo 62%" sin que sea un número inventado.
- **El techo honesto sigue visible.** ~4% de las fallas (4 de 95) no tienen precursor; el modelo no puede anticiparlas. El recall@5 de 0,875 es sobre las que sí muestran señal, y en datos reales bajaría.

### Analogía

Es el **triage de una guardia**: el médico residente no diagnostica solo; ordena a los pacientes por urgencia para que el especialista atienda primero a quien más lo necesita. El calendario es el paciente que pregunta "¿hace cuánto que no me veo?"; el modelo mira además los signos vitales.

### Nota de proceso

El primer intento de evaluación agrupaba todas las horas del test y calculaba precision@k sobre el total. Eso premiaba concentrar alertas en los días con más fallas y castigaba los días tranquilos. Se corrigió agrupando por día: cada jornada compite por separado, que es como se usa la lista.

---

## 10. Etapa 7 — Explicabilidad por equipo (T7)

### Qué hicimos

Agregamos la capa que responde **por qué** el modelo marcó a una bomba: `src/pumpguard/explain.py` calcula las contribuciones exactas de cada feature al score usando TreeSHAP nativo de LightGBM (`pred_contrib=True`). Para cada equipo-día se obtiene un empujón con signo, y la suma de todos los empujones más el valor base reconstruye el score crudo del modelo.

También agregamos `scripts/explain_risk.py`, que elige un día del bloque de test, rankea las bombas por riesgo y escribe `data/processed/risk_explanations.json` con los conductores de cada una. La lógica de entrenamiento se extrajo a `fit_models()` para que la evaluación y la explicación usen exactamente el mismo modelo.

### Decisiones importantes

1. **Contribuciones nativas, sin dependencia extra.** LightGBM ya implementa TreeSHAP exacto para árboles; sumar `shap` habría agregado peso sin mejorar la fidelidad.
2. **Se explica el modelo crudo, no la probabilidad calibrada.** La calibración es monótona, así que el orden y el signo de los empujones no cambian; el dashboard muestra el porcentaje calibrado por separado.
3. **Empujones positivos para accionar.** Para la lista de prioridades mostramos solo las features que **suben** el riesgo; los empujones negativos también existen, pero no ayudan a decidir a quién revisar primero.
4. **La explicación es del modelo, no del mundo.** Si el modelo aprendió un atajo, la contribución lo muestra con honestidad.

### Resultado medido (ejemplo: 31/12/2025)

| Equipo | Riesgo 7d | Conductor principal | Valor | Contribución |
|---|---|---|---|---|
| PUMP-053 | 65,0% | `vibration_ma168` | 17,11 | +8,106 |
| PUMP-053 | 65,0% | `vibration_ma24` | 16,15 | +3,878 |
| PUMP-053 | 65,0% | `hours_since_maintenance` | 1.427 h | +1,773 |
| PUMP-042 | 15,4% | `motor_current_ma168` | 54,16 | +1,829 |
| PUMP-026 | 4,8% | `flow_rate_ma168` | 91,85 | +1,541 |

La reconstrucción del score tiene un error máximo de 8,5 × 10⁻¹⁴, verificado por test: la explicación no es una aproximación, es exactamente lo que hizo el modelo.

### Por qué importa

- Cubre el entregable pendiente de S7: **"principales variables que explican el riesgo"**.
- Un planner no puede accionar un número sin motivo. "PUMP-053, 65%, vibración sostenida altísima y 1.427 h sin service" sí se puede convertir en una orden de trabajo.
- La explicación también sirve para auditar el modelo: si un día empuja por una variable sin sentido operativo, hay que investigar.

### Analogía

Es el médico que no solo dice "usted está en riesgo alto", sino que señala los tres análisis que dispararon la alarma. El paciente (el planner) puede discutir el diagnóstico y decidir el tratamiento.

### Límites

- **Asociación, no causalidad.** En el simulador la vibración *causa* el desgaste; en datos reales habría que validarlo con mantenimiento.
- **Log-odds no es probabilidad.** Un empujón de +8 no significa "+8%". El porcentaje calibrado va aparte.
- **La explicación hereda los sesgos del modelo.** No es una auditoría independiente del mundo.

---

## 11. Etapa 8 — Dashboard de mantenimiento (T8)

### Qué hicimos

Tres piezas separadas por responsabilidad:

1. `src/pumpguard/dashboard.py` — funciones puras y testeables que deciden qué se muestra: rankear la flota del día, marcar alertas contra el umbral, convertir riesgo en orden de prioridad y recortar la historia de un equipo.
2. `scripts/build_dashboard_data.py` — entrena y calibra el mismo LightGBM de la etapa 6, puntúa el bloque de test, calcula las explicaciones y materializa cinco archivos chicos en `data/processed/dashboard/`.
3. `app.py` — dashboard Streamlit que solo lee esos archivos. Se corre con `uv run streamlit run app.py`.

### Qué se ve

- **Lista priorizada** con riesgo a 7 días, criticidad, alerta y los dos conductores principales de cada equipo.
- **Recomendación de intervención**: los primeros cinco equipos explicados en lenguaje de taller.
- **Alertas** del día contra el umbral operativo (0,282, elegido por F1 en validación).
- **Detalle por equipo**: empujones TreeSHAP, historia del riesgo, sensores normalizados contra la propia línea base, horas sin mantenimiento y eventos de mantenimiento/falla.
- **Vista de flota**: distribución de riesgo, alertas por sitio y criticidad, y la historia de riesgo de los ocho equipos más riesgosos.

### Decisiones importantes

1. **La app no entrena.** Interactuar con filtros no puede cambiar el modelo ni tardar minutos; el script precomputa y la app solo renderiza.
2. **La prioridad es política, no modelo.** `priority_score = riesgo_7d × peso_criticidad` (A = 1,5, B = 1,0, C = 0,6). Los pesos están visibles en un diccionario para que un planner los discuta y los cambie. El riesgo sigue siendo del modelo; la criticidad es del negocio.
3. **Solo datos no vistos.** El tablero puntúa el bloque de test (nov–dic), nunca el entrenamiento, para no mostrar una performance inflada.
4. **Riesgo calibrado y explicación cruda, separados.** El número grande es probabilidad calibrada; los empujones son log-odds. La calibración es monótona, así que el orden se mantiene.
5. **Funciones puras testeadas.** El orden, el umbral inclusivo, la política de criticidad y la ventana de historia se testean sin levantar Streamlit.

### Resultado medido (31/12/2025, último día del test)

| Prioridad | Equipo | Sitio | Crit. | Riesgo 7d | Score |
|---|---|---|---|---|---|
| 1 | PUMP-053 | Central Station | A | 65,0% | 0,976 |
| 2 | PUMP-042 | South Plant | A | 15,4% | 0,231 |
| 3 | PUMP-026 | Central Station | B | 4,8% | 0,048 |
| 4 | PUMP-030 | Central Station | A | 2,6% | 0,038 |
| 5 | PUMP-021 | South Plant | B | 1,2% | 0,012 |

El día tiene **una sola alerta** (PUMP-053) sobre 60 equipos; el riesgo medio de la flota es 1,7%. El orden de prioridad no es idéntico al de riesgo puro: PUMP-047 (criticidad A) sube del puesto 10 al 6, que es exactamente lo que busca la política.

Para PUMP-053 el tablero resume: `Vibration (7-day avg) 17.1 (+8.11) · Vibration (24 h avg) 16.2 (+3.88) · Hours since maintenance 1,427 (+1.77)`.

### Por qué importa

- Cierra S7 completo: equipos ordenados, riesgo a 7 días, variables explicativas, histórico, alertas y recomendación.
- El proyecto deja de ser un notebook y pasa a ser una herramienta que un planner puede abrir un lunes a la mañana.
- La separación datos/app permite mostrar el mismo tablero con otro umbral o con otra política de criticidad sin reentrenar.

### Límites

- **Datos sintéticos.** El tablero demuestra el flujo completo; en producción habría que conectar SCADA/CMMS reales y revalidar.
- **Un solo umbral global.** Costos distintos por sitio o tipo de bomba pedirían umbrales por segmento.
- **La criticidad es estática.** No considera producción del día, stock de repuestos ni disponibilidad de brigadas.
- **Streamlit es local.** Para compartirlo hace falta correrlo o desplegarlo; no es un servicio con autenticación.

---

## 12. Lo que todavía no vamos a afirmar

Para mantener honestidad técnica:

- No vamos a decir que el modelo “predice fallas” como certeza. Va a estimar **probabilidad/riesgo**.
- No vamos a usar métricas que oculten el desbalance. En fallas raras, accuracy puede ser engañosa.
- No vamos a evaluar con filas mezcladas al azar en el tiempo si eso filtra futuro. La validación debe respetar el tiempo.
- No vamos a esconder las fallas súbitas: son parte del límite real del problema.

---

## 13. Glosario rápido

- **EDA:** Exploratory Data Analysis; mirar y entender los datos antes de modelar.
- **Latent wear:** desgaste interno no observado directamente.
- **Lead time:** cuánto tiempo antes de la falla aparece una señal útil.
- **Leakage (fuga de datos):** cuando el modelo ve información del futuro o de la respuesta.
- **Precision@k:** de los K equipos que marqué como más riesgosos, cuántos realmente fallaban/importaban.
- **PR-AUC:** métrica útil cuando la clase positiva es rara, como las fallas.
- **AUC univariado:** cuánto separa una sola feature a los equipos en riesgo de los sanos (0,5 = azar).
- **Feature causal:** feature calculada solo con información disponible hasta ese instante.

---

## 14. Bitácora de ejecución

| Fecha | Etapa | Acción | Resultado |
|---|---|---|---|
| 2026-05-15 | 1-3 | Referencias, simulador, validación | Dataset generado y validado; 6/6 tests; ruff limpio |
| 2026-05-15 | 4 | Inicio EDA en Colab | Notebook conectado; archivos cargados por el usuario; inspección inicial en curso |
| 2026-12-05 | 4 | EDA local en Jupyter (VS Code) | Secciones 7.1–7.9; casos PUMP-024 y PUMP-059; notebook reproducible desde el repo |
| 2026-12-05 | 5 | Ingeniería de features | 41 features causales; 515.520 filas; tests 13/13; ruff limpio |
| 2026-12-05 | 6 | Modelo de riesgo a 7 días | PR-AUC 0,657 vs calendario 0,096; recall@5 0,875; Brier 0,017; tests 24/24; ruff limpio |
| 2026-12-06 | 7 | Explicabilidad por equipo | TreeSHAP nativo; reconstrucción exacta del score; `risk_explanations.json`; tests 28/28; ruff limpio |
| 2026-12-06 | 8 | Dashboard de mantenimiento | Streamlit + Altair; 60 equipos, 61 días, 1 alerta el 31/12; datos precomputados; tests 45/45; ruff limpio |
