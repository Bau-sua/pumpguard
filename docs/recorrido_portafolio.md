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
| 4. EDA | ¿Qué patrones aparecen antes de una falla? | En curso |
| 5. Features | ¿Cómo convertimos señales crudas en señales útiles? | Pendiente |
| 6. Modelo | ¿Podemos estimar riesgo a 7 días con evaluación honesta? | Pendiente |
| 7. Explicabilidad | ¿Por qué el modelo marca riesgo en un equipo? | Pendiente |
| 8. Dashboard | ¿Cómo lo ve una persona de mantenimiento? | Pendiente |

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

## 7. Etapa 4 — EDA (en curso)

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

**Resultado observado:** *(pendiente)*

### 7.3 Distribución de fallas

**Qué vamos a hacer:** contar fallas por tipo, por equipo y por tiempo.

**Por qué:** si un tipo de falla domina todo, el modelo puede volverse “miopía”: aprende bien ese caso y mal los demás.

**Analogía:** si en una escuela solo evaluás matemáticas, no sabés cómo le va al alumno en las otras materias.

**Resultado observado:** *(pendiente)*

### 7.4 Señales antes de la falla

**Qué vamos a hacer:** comparar el comportamiento de sensores en ventanas sanas vs. ventanas cercanas a falla.

**Por qué:** acá buscamos la “huella” de cada modo de falla. Por ejemplo, desgaste de rodamiento suele empujar vibración; sobrecalentamiento empuja temperatura.

**Analogía:** no es lo mismo un auto que vibra al frenar que uno que calienta en subida. El síntoma orienta la causa.

**Resultado observado:** *(pendiente)*

### 7.5 El contexto operativo (la trampa clásica)

**Qué vamos a hacer:** mirar sensores junto con carga/operación.

**Por qué:** una bomba trabajando a pleno puede estar más caliente que una bomba al ralentí, sin estar fallando. Si comparamos temperaturas crudas sin contexto, confundimos “trabaja mucho” con “está enferma”.

**Analogía:** después de correr, tu corazón late más rápido. Eso no significa enfermedad; significa contexto.

**Resultado observado:** *(pendiente)*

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

**Resultado observado:** *(pendiente)*

---

## 8. Lo que todavía no vamos a afirmar

Para mantener honestidad técnica:

- No vamos a decir que el modelo “predice fallas” como certeza. Va a estimar **probabilidad/riesgo**.
- No vamos a usar métricas que oculten el desbalance. En fallas raras, accuracy puede ser engañosa.
- No vamos a evaluar con filas mezcladas al azar en el tiempo si eso filtra futuro. La validación debe respetar el tiempo.
- No vamos a esconder las fallas súbitas: son parte del límite real del problema.

---

## 9. Glosario rápido

- **EDA:** Exploratory Data Analysis; mirar y entender los datos antes de modelar.
- **Latent wear:** desgaste interno no observado directamente.
- **Lead time:** cuánto tiempo antes de la falla aparece una señal útil.
- **Leakage (fuga de datos):** cuando el modelo ve información del futuro o de la respuesta.
- **Precision@k:** de los K equipos que marqué como más riesgosos, cuántos realmente fallaban/importaban.
- **PR-AUC:** métrica útil cuando la clase positiva es rara, como las fallas.

---

## 10. Bitácora de ejecución

| Fecha | Etapa | Acción | Resultado |
|---|---|---|---|
| 2026-05-15 | 1-3 | Referencias, simulador, validación | Dataset generado y validado; 6/6 tests; ruff limpio |
| 2026-05-15 | 4 | Inicio EDA en Colab | Notebook conectado; archivos cargados por el usuario; inspección inicial en curso |
