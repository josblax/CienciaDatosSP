# Autopráctica 7.1: Ciencia de datos aplicada a wearables (Fitbit)

**Curso:** Ciencia de Datos en el Sector Privado
**Tema:** 7.1 Desempeño y usos personales
**Modalidad:** Individual o en parejas
**Duración estimada:** 2 a 3 horas
**Herramientas:** Anaconda Cloud (JupyterLab), Python, `pandas`, `numpy`, `matplotlib`, `scikit-learn`

---

## 1. Objetivo

Que el alumno construya, paso a paso, un análisis exploratorio de datos reales de pulseras de actividad para:

1. Evaluar la **calidad** de los datos y limpiarlos con criterio.
2. Describir **cómo se mueven y duermen** los usuarios.
3. **Segmentar** a los usuarios con reglas de negocio y con aprendizaje no supervisado (K-Means).
4. Distinguir entre un **hallazgo real** y un **artefacto de medición**: un resultado que aparece por la forma en que el dispositivo genera los datos.

---

## 2. Contexto del caso

Una empresa de tecnología para el bienestar te contrata como analista de datos. Quiere lanzar nuevas funciones en su app y pide responder con datos:

> "¿Cómo usan nuestros clientes la pulsera? ¿Qué tan activos son? ¿Hay grupos de usuarios distintos a los que les hablemos diferente? ¿La actividad se relaciona con el sueño?"

---

## 3. Datos

**Dataset:** FitBit Fitness Tracker Data (Kaggle, licencia CC0, dominio público)
https://www.kaggle.com/datasets/arashnic/fitbit

Descarga el ZIP y descomprímelo. Usa la carpeta `Fitabase Data 4.12.16-5.12.16` (periodo del 12 de abril al 12 de mayo de 2016).

| Archivo | Uso | ¿Obligatorio? |
|---|---|---|
| `dailyActivity_merged.csv` | Pasos, distancia, minutos por intensidad y calorías por día | Sí |
| `sleepDay_merged.csv` | Minutos dormidos y minutos en cama por noche | Sí |
| `hourlySteps_merged.csv` | Pasos por hora | Opcional |

> **Ojo con las copias:** en Kaggle hay copias parciales de este dataset subidas por otros usuarios, sin licencia ni fuente. Usa el original. Verificar de dónde viene un dataset y con qué licencia también es parte del trabajo de un científico de datos.

---

## 4. Preparación del entorno

1. Entra a Anaconda Cloud y abre JupyterLab.
2. Crea una carpeta `fitbit` y sube ahí los CSV.
3. Dentro de esa carpeta, crea un notebook nuevo: `Autopractica_7_1_<tu_nombre>.ipynb`.
4. Para cada paso de la sección 5:
   - Crea una **celda de Markdown** con el título del paso.
   - Crea una **celda de código**, escribe o completa el código y ejecútala.
   - Revisa el **punto de control**: si tu resultado no coincide, corrige antes de seguir.
   - Agrega una **celda de Markdown** con tu interpretación (2 a 4 líneas).

> Las partes marcadas con `TODO` las completas tú. Conforme avances, el código viene cada vez menos completo.

---

## 5. Construcción paso a paso

### Paso 0. Librerías y configuración

Importa las librerías y define una función para leer los archivos.

```python
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "2"   # evita una advertencia en Anaconda Cloud

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

RUTA_DATOS = "."   # "." = misma carpeta que el notebook

AZUL, NARANJA, AQUA, AMARILLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
PALETA = [AZUL, NARANJA, AQUA, AMARILLO]
plt.rcParams.update({"figure.figsize": (9, 4.5), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3"})

def leer(nombre):
    return pd.read_csv(os.path.join(RUTA_DATOS, nombre))
```

**Punto de control:** la celda corre sin errores ni mensajes.

---

### Paso 1. Carga de datos

```python
actividad = leer("dailyActivity_merged.csv")
sueno = leer("sleepDay_merged.csv")

# El archivo por hora es opcional
HAY_HORAS = os.path.exists(os.path.join(RUTA_DATOS, "hourlySteps_merged.csv"))
pasos_hora = leer("hourlySteps_merged.csv") if HAY_HORAS else None
print("¿Hay archivo por hora?", HAY_HORAS)

print(actividad.shape, sueno.shape)
actividad.head()
```

**Punto de control:** `actividad` tiene **940 filas x 15 columnas** y `sueno` tiene **413 filas x 5 columnas**.

**Interpreta:** ¿qué representa una fila en cada tabla? ¿Qué columnas te parecen más útiles para el negocio?

---

### Paso 2. Calidad de datos

Convierte las fechas, busca nulos y duplicados, y cuenta usuarios.

```python
actividad["ActivityDate"] = pd.to_datetime(actividad["ActivityDate"], format="%m/%d/%Y")
sueno["SleepDay"] = pd.to_datetime(sueno["SleepDay"], format="%m/%d/%Y %I:%M:%S %p")

for nombre, df in [("Actividad", actividad), ("Sueño", sueno)]:
    print(f"{nombre}: nulos={df.isna().sum().sum()}, "
          f"duplicados={df.duplicated().sum()}, usuarios={df['Id'].nunique()}")

# TODO 2.1: elimina los duplicados de 'sueno' (usa .drop_duplicates().copy())
sueno = ...

print("Periodo:", actividad["ActivityDate"].min().date(), "a", actividad["ActivityDate"].max().date())
```

Ahora detecta los **días sin uso**: días con 0 pasos y 1,440 minutos sedentarios (la pulsera estuvo guardada todo el día).

```python
# TODO 2.2: crea una máscara booleana 'sin_uso' con las dos condiciones
sin_uso = ...

print(f"Días sin uso: {sin_uso.sum()} ({sin_uso.mean():.1%})")
actividad = actividad[~sin_uso].copy()
```

**Punto de control:** 33 usuarios en actividad, 24 en sueño, 3 duplicados en sueño y **72 días sin uso (7.7%)**.

**Interpreta:** ¿por qué un día sin uso no debe contarse como un día sedentario? ¿Qué significa que solo 24 de 33 usuarios registren sueño?

---

### Paso 3. Adherencia: ¿cuántos días usó cada quien la pulsera?

```python
dias_por_usuario = actividad.groupby("Id")["ActivityDate"].nunique().sort_values()

fig, ax = plt.subplots()
ax.bar(range(len(dias_por_usuario)), dias_por_usuario.values, color=AZUL)
ax.set_title("Días con registro por usuario")
ax.set_xlabel("Usuario (ordenado)"); ax.set_ylabel("Días"); ax.set_xticks([])
plt.show()

# TODO 3.1: imprime la estadística descriptiva de dias_por_usuario (.describe())
```

**Punto de control:** mediana de **30 días** y mínimo de **3 días**.

**Interpreta:** ¿la adherencia es alta o baja? ¿Qué tan confiable es el promedio de un usuario con 3 días de datos?

---

### Paso 4. Estadística descriptiva de la actividad

```python
columnas = ["TotalSteps", "VeryActiveMinutes", "FairlyActiveMinutes",
            "LightlyActiveMinutes", "SedentaryMinutes", "Calories"]
print(actividad[columnas].describe().T.round(1))
```

Grafica un histograma de `TotalSteps` con una línea vertical en la meta de 10,000 pasos.

```python
fig, ax = plt.subplots()
# TODO 4.1: histograma de actividad["TotalSteps"] con bins=30 y color=AZUL
# TODO 4.2: línea vertical en 10000 (ax.axvline) con linestyle="--"
ax.set_title("Distribución de pasos diarios")
ax.set_xlabel("Pasos por día"); ax.set_ylabel("Número de días")
plt.show()
```

**Punto de control:** **868 días**; media de **8,271.5 pasos**, mediana de **7,969**; minutos muy activos con media de **22.9** y mediana de **7**.

**Interpreta:**
- ¿Por qué en los minutos muy activos la media es tres veces la mediana? ¿Cuál conviene reportar?
- Revisa el mínimo de `Calories`. ¿Es posible quemar esa cantidad en un día completo? ¿Qué te dice sobre la limpieza del Paso 2?

---

### Paso 5. ¿En qué se va el día?

Calcula el promedio de minutos por intensidad y grafícalo en barras horizontales.

```python
minutos = actividad[["VeryActiveMinutes", "FairlyActiveMinutes",
                     "LightlyActiveMinutes", "SedentaryMinutes"]].mean()
minutos.index = ["Muy activo", "Moderado", "Ligero", "Sedentario"]

# TODO 5.1: gráfica de barras horizontales (ax.barh) con 'minutos'
# TODO 5.2: agrega a cada barra una etiqueta con minutos y porcentaje del total
#           Pista: for i, v in enumerate(minutos.values): ax.text(v + 10, i, f"...")
```

**Punto de control:** sedentario aproximadamente **954 minutos (79%)**.

**Interpreta:** ¿se puede afirmar que los usuarios pasan el 79% del día sentados? Anota tu respuesta: la retomarás en el Paso 10.

---

### Paso 6. Pasos contra calorías

```python
# TODO 6.1: calcula la correlación r entre TotalSteps y Calories (.corr())
r = ...

fig, ax = plt.subplots()
# TODO 6.2: diagrama de dispersión pasos (X) vs. calorías (Y), s=14, alpha=0.5
# TODO 6.3: recta de tendencia. Pista: m, b = np.polyfit(x, y, 1)
ax.set_title(f"Pasos vs. calorías (r = {r:.2f})")
plt.show()
```

**Punto de control:** **r = 0.57**.

**Interpreta:** ¿qué tan fuerte es la relación? Calcula r² e interprétalo. ¿Qué otras variables, que no vienen en el dataset, explican las calorías?

---

### Paso 7. ¿Cuándo se mueven?

```python
dias_es = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

# TODO 7.1: crea la columna "DiaSemana" con actividad["ActivityDate"].dt.dayofweek
# TODO 7.2: calcula 'por_dia' = promedio de TotalSteps por DiaSemana (groupby)
# TODO 7.3: gráfica de barras con dias_es en el eje X

if HAY_HORAS:
    pasos_hora["ActivityHour"] = pd.to_datetime(pasos_hora["ActivityHour"],
                                                format="%m/%d/%Y %I:%M:%S %p")
    # TODO 7.4: crea la columna "Hora" (.dt.hour), promedia StepTotal por hora
    #           y grafica. ¿Cuál es la hora pico?
```

**Punto de control:** el día más activo es el **martes** y el menos activo, el **domingo**.

**Interpreta:** la diferencia entre el mejor y el peor día es de unos 15%. ¿Te parece suficiente para decidir cuándo mandar notificaciones? ¿Qué prueba estadística usarías para confirmarlo?

---

### Paso 8. Segmentación por reglas (Tudor-Locke)

Clasifica a cada usuario según su promedio de pasos diarios:

| Nivel | Pasos promedio por día |
|---|---|
| Sedentario | menos de 5,000 |
| Poco activo | 5,000 a 7,499 |
| Algo activo | 7,500 a 9,999 |
| Activo | 10,000 o más |

```python
prom_usuario = actividad.groupby("Id").agg(
    pasos=("TotalSteps", "mean"), calorias=("Calories", "mean"),
    sedentario=("SedentaryMinutes", "mean"), muy_activo=("VeryActiveMinutes", "mean"))

# TODO 8.1: crea la columna "Nivel" con pd.cut usando los cortes de la tabla
#           bins=[0, 5000, 7500, 10000, np.inf]
# TODO 8.2: cuenta usuarios por nivel y grafícalo en barras
```

**Punto de control:** **7** sedentarios, **9** poco activos, **10** algo activos y **7** activos.

**Interpreta:** ¿qué porcentaje de usuarios camina menos de 7,500 pasos? ¿Qué le recomendarías a la empresa para ese grupo?

---

### Paso 9. Segmentación con K-Means

Ahora deja que un algoritmo encuentre los grupos usando tres variables: pasos, minutos sedentarios y minutos muy activos.

```python
X = StandardScaler().fit_transform(prom_usuario[["pasos", "sedentario", "muy_activo"]])

# TODO 9.1: método del codo. Calcula la inercia para k = 1 a 7 y grafícala
#           Pista: KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_

K = 3   # TODO 9.2: ajusta según tu gráfica del codo
# TODO 9.3: asigna el cluster a cada usuario en prom_usuario["Cluster"]
# TODO 9.4: imprime el promedio de pasos, sedentario, muy_activo y calorías por cluster
# TODO 9.5: dispersión pasos (X) vs. sedentario (Y), un color por cluster
```

**Punto de control:** con k = 3 obtienes un grupo de unos **5,400 pasos**, uno de unos **8,500** y uno de unos **11,700**. El número de cada cluster puede salir distinto: K-Means los numera al azar.

**Interpreta:** ponle nombre a cada cluster según sus características. ¿Te convencen los grupos? Anota tu respuesta: la retomarás en el Paso 10.

---

### Paso 10. Actividad y sueño

Une la actividad con el sueño por usuario y fecha.

```python
sueno["Fecha"] = sueno["SleepDay"].dt.normalize()
union = actividad.merge(sueno, left_on=["Id", "ActivityDate"],
                        right_on=["Id", "Fecha"], how="inner")
union["HorasDormidas"] = union["TotalMinutesAsleep"] / 60

# TODO 10.1: correlación entre SedentaryMinutes y TotalMinutesAsleep
# TODO 10.2: dispersión SedentaryMinutes (X) vs. HorasDormidas (Y)
#            con una línea horizontal en 7 horas
# TODO 10.3: porcentaje de noches con menos de 7 horas de sueño
# TODO 10.4: minutos promedio despierto en cama (TotalTimeInBed - TotalMinutesAsleep)
```

**Punto de control:** **r = −0.60**, **44%** de noches con menos de 7 horas y **39 minutos** despierto en cama.

**Pregunta clave:** a mayor sedentarismo, menos sueño. ¿Es un hallazgo sobre el estilo de vida de los usuarios? Antes de responder, haz la siguiente comprobación.

Un día tiene **1,440 minutos**. Suma los minutos de actividad (las cuatro intensidades) más los minutos dormidos:

```python
# TODO 10.5: crea union["MinutosTotales"] = suma de las 4 columnas de minutos
# TODO 10.6: crea union["MinutosMasSueno"] = MinutosTotales + TotalMinutesAsleep
# TODO 10.7: imprime .describe() de MinutosMasSueno
```

Por último, revisa qué usuarios duermen con la pulsera en cada cluster del Paso 9:

```python
usa_noche = prom_usuario.index.isin(sueno["Id"].unique())
print(pd.crosstab(prom_usuario["Cluster"], usa_noche, colnames=["¿Registra sueño?"]))
```

**Punto de control:** la mediana de `MinutosMasSueno` es de unos **1,414 minutos**. Uno de los clusters tiene a **todos** sus usuarios registrando sueño.

**Interpreta (la pregunta más importante de la práctica):**
- ¿La correlación de −0.60 es un hallazgo real o un **artefacto de medición**? Justifica con la suma de minutos.
- Vuelve a tu respuesta del Paso 5: ¿el 79% de sedentarismo es real?
- Vuelve a tu respuesta del Paso 9: ¿los clusters separan estilos de vida o hábitos de uso del dispositivo?

---

## 6. Actividad final (sin código guía)

Crea una sección **"Paso 11. Segmentación corregida"** que:

1. Excluya a los usuarios con **menos de 7 días** de registro.
2. Excluya los días con datos imposibles (por ejemplo, **menos de 1,000 calorías**) y reporte cuántos eliminó.
3. Repita K-Means **sin** la variable de minutos sedentarios: usa solo `pasos` y `muy_activo`.
4. Compare en una tabla los clusters originales (Paso 9) con los corregidos.
5. Explique en un párrafo qué cambió y por qué.

---

## 7. Entregables

1. **Notebook** (`.ipynb`) ejecutado de principio a fin con **Kernel → Restart Kernel and Run All Cells**, con todas las celdas de interpretación.
2. **PDF del notebook** (File → Save and Export Notebook As → PDF; si falla, exporta a HTML e imprime como PDF).
3. **Reporte ejecutivo** de máximo 2 páginas dirigido a la empresa con:
   - Los 3 hallazgos principales, cada uno con su cifra.
   - El artefacto de medición explicado en lenguaje no técnico.
   - 3 recomendaciones de negocio justificadas con datos.

---

## 8. Preguntas de reflexión

1. La muestra son 33 voluntarios. ¿Qué sesgos tiene y hasta qué punto se pueden generalizar los resultados?
2. ¿Qué segmentación le presentarías a un director comercial: la de reglas (Paso 8) o la de K-Means corregida (Paso 11)? ¿Por qué?
3. ¿Qué valor económico (ROI) tendría para la empresa que más usuarios durmieran con la pulsera puesta?
4. Los datos de sueño y ritmo cardiaco son datos personales sensibles. ¿Qué consentimiento debería pedir la empresa y para qué usos?
5. Menciona otro dato de un dispositivo o app que conozcas que podría tener un artefacto de medición parecido.

---

## 9. Rúbrica

| Criterio | Puntos |
|---|---|
| Pasos 0 a 4: carga, limpieza y descripción correctas (puntos de control) | 15 |
| Pasos 5 a 8: gráficas completas y segmentación por reglas | 15 |
| Paso 9: K-Means con método del codo y perfil de clusters | 10 |
| Paso 10: comprobación del artefacto bien argumentada | 20 |
| Actividad final: segmentación corregida y comparación | 15 |
| Interpretaciones en cada paso | 10 |
| Reporte ejecutivo con recomendaciones fundamentadas | 10 |
| Preguntas de reflexión | 5 |
| **Total** | **100** |

**Penalizaciones:**
- Notebook que no corre de principio a fin: **−15**.
- Pasos sin celda de interpretación: **−2 por paso**.
- Usar una copia del dataset distinta a la original sin justificarlo: **−5**.
