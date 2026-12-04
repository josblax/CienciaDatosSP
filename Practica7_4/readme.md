# Autopráctica 7.4: Ciencia de datos aplicada a la ubicación y la movilidad (ECOBICI)

**Curso:** Ciencia de Datos en el Sector Privado
**Tema:** 7.4 Ubicación de usuario móvil en tiempo real
**Modalidad:** Individual o en parejas
**Duración estimada:** 3 a 4 horas
**Herramientas:** Anaconda Cloud (JupyterLab), Python, `pandas`, `numpy`, `matplotlib`, `scikit-learn`

---

## 1. Objetivo

Que el alumno construya, paso a paso, un análisis de datos de ubicación de un sistema de bicicletas compartidas para:

1. Limpiar datos de viajes reales y unirlos con **coordenadas geográficas**.
2. Encontrar **cuándo y dónde** se concentra la demanda.
3. Detectar el **problema de rebalanceo**: estaciones que se vacían y estaciones que se llenan.
4. Calcular **distancias y velocidades** a partir de coordenadas (fórmula de Haversine).
5. Definir **zonas operativas** con clustering y hacer un **pronóstico simple** de demanda.
6. Medir el **riesgo de reidentificación** en datos de ubicación "anónimos".

---

## 2. Contexto del caso

El área de operaciones de ECOBICI te contrata como científico de datos. La directora de operaciones pide:

> "Cada mañana hay estaciones vacías donde la gente quiere tomar bici y estaciones llenas donde no puede dejarla. Necesito saber dónde pasa, a qué hora y cuántas bicis hay que mover. Y antes de publicar más datos, quiero saber si nuestros datos abiertos ponen en riesgo la privacidad de los usuarios."

---

## 3. Conceptos clave

| Concepto | Qué es |
|---|---|
| **Fuente** | Estación que en la mañana **pierde** bicis: salen más de las que llegan (zonas habitacionales) |
| **Sumidero** | Estación que en la mañana **gana** bicis: llegan más de las que salen (zonas de oficinas) |
| **Rebalanceo** | Mover bicis en camión de los sumideros a las fuentes para que el sistema funcione |
| **Haversine** | Fórmula que calcula la distancia en línea recta entre dos puntos de la Tierra a partir de su latitud y longitud |
| **Reidentificación** | Descubrir a qué persona pertenece un registro "anónimo" cruzando unos pocos datos |
| **GBFS** | Estándar con el que los sistemas de bicis publican en **tiempo real** cuántas bicis hay en cada estación |

---

## 4. Datos

**Fuente:** datos abiertos de ECOBICI
https://ecobici.cdmx.gob.mx/datos-abiertos/

Descarga dos archivos:

| Archivo | Contenido | Dónde |
|---|---|---|
| **Viajes de un mes** (CSV) | Un renglón por viaje: estación y hora de retiro, estación y hora de arribo, edad y género del usuario | Sección de datos abiertos, archivo mensual más reciente |
| **Estaciones** (CSV) | Número de estación con latitud y longitud | Portal de Datos Abiertos de la CDMX, conjunto "Cicloestaciones Ecobici (nuevo sistema)", archivo "Características cicloestaciones ecobici" (datos.cdmx.gob.mx/dataset/cicloestaciones-ecobici-nuevo-sistema). **No uses el del "Sistema Anterior".** |

> **Ojo con el tamaño:** un mes completo tiene más de un millón de viajes (decenas de MB). Súbelo a Anaconda Cloud con calma.

> **Ojo con los formatos:** los nombres de columnas y la forma de escribir los números de estación cambian entre años (por ejemplo, `001`, `1` o `CE-001`). El código del Paso 1 y del Paso 4 está preparado para eso, pero **revisa siempre los puntos de control**.

---

## 5. Preparación del entorno

1. Entra a Anaconda Cloud y abre JupyterLab.
2. Crea una carpeta `ecobici`, sube ahí los dos CSV y crea un notebook nuevo: `Autopractica_7_4_<tu_nombre>.ipynb`.
3. Para cada paso de la sección 6:
   - Crea una **celda de Markdown** con el título del paso.
   - Crea una **celda de código**, escribe o completa el código y ejecútala.
   - Revisa el **punto de control** antes de seguir.
   - Agrega una **celda de Markdown** con tu interpretación (2 a 4 líneas).

> Las partes marcadas con `TODO` las completas tú. Conforme avances, el código viene cada vez menos completo.

---

## 6. Construcción paso a paso

### Paso 0. Librerías y configuración

```python
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "2"   # evita una advertencia en Anaconda Cloud
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.cluster import KMeans

ARCHIVO_VIAJES = "datos_abiertos_2025_10.csv"      # TODO: el nombre de tu archivo de viajes
ARCHIVO_ESTACIONES = "cicloestaciones_ecobici.csv" # TODO: el nombre de tu archivo de estaciones
# Nota: el catálogo oficial viene en codificación Latin-1 (por la ñ y los acentos); leer_csv() lo resuelve
COL_EST_ID, COL_LAT, COL_LON = "num_cicloe", "latitud", "longitud"   # se revisan en el Paso 4

AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#9a9a94"
PALETA = [AZUL, NARANJA, "#1baf7a", "#eda100", "#7e57c2", "#e05d9c", "#4e9a06", "#8d6e63"]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
plt.rcParams.update({"figure.figsize": (9, 4.5), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e3"})
```

**Punto de control:** la celda corre sin errores.

---

### Paso 1. Carga de viajes

Los nombres de columnas cambian entre años (`Ciclo_EstacionArribo`, `Fecha Arribo`, etc.). Esta función busca cada columna por las palabras que contiene:

```python
def leer_csv(ruta, **kw):
    """Lee un CSV en UTF-8 y, si falla, en Latin-1 (los archivos oficiales de la CDMX suelen venir así)."""
    try:
        return pd.read_csv(ruta, **kw)
    except UnicodeDecodeError:
        return pd.read_csv(ruta, encoding="latin-1", **kw)

crudo = leer_csv(ARCHIVO_VIAJES, dtype=str, low_memory=False)
print(f"Filas: {len(crudo):,}")
print("Columnas:", list(crudo.columns))

def buscar(columnas, *palabras):
    """Primera columna cuyo nombre contiene todas las palabras (sin importar mayúsculas)."""
    for c in columnas:
        limpio = c.lower().replace(" ", "_")
        if all(p in limpio for p in palabras):
            return c
    return None

cols = crudo.columns
mapa = {
    "est_retiro": buscar(cols, "estacion", "retiro"),
    "est_arribo": buscar(cols, "estacion", "arribo"),
    "fecha_retiro": buscar(cols, "fecha", "retiro"),
    "hora_retiro": buscar(cols, "hora", "retiro"),
    "fecha_arribo": buscar(cols, "fecha", "arribo"),
    "hora_arribo": buscar(cols, "hora", "arribo"),
    "genero": buscar(cols, "genero"),
    "edad": buscar(cols, "edad"),
}
print(mapa)
viajes = crudo[[v for v in mapa.values() if v]].rename(columns={v: k for k, v in mapa.items() if v})
del crudo   # libera memoria
viajes.head()
```

**Punto de control:** más de **un millón** de viajes y ningún valor `None` en las seis primeras entradas de `mapa`. Si alguna sale `None`, escribe a mano el nombre correcto de la columna en `mapa`.

**Interpreta:** ¿qué representa una fila? ¿Qué datos del usuario trae cada viaje?

---

### Paso 2. Limpieza

Une fecha y hora, calcula la duración y normaliza los números de estación. Con más de un millón de viajes, dos detalles hacen la diferencia entre segundos y muchos minutos: indicar el **formato de fecha** explícito y normalizar solo los **valores distintos** de estación:

```python
import time
t_ini = time.time()

def detectar_formato(muestra):
    """Prueba formatos comunes en una muestra y devuelve el que interpreta mejor las fechas."""
    formatos = ["%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"]
    ok = {f: pd.to_datetime(muestra, format=f, errors="coerce").notna().mean() for f in formatos}
    mejor = max(ok, key=ok.get)
    print(f"Formato de fecha detectado: {mejor} ({ok[mejor]:.0%} de la muestra)")
    return mejor

texto_ini = viajes["fecha_retiro"].str.strip() + " " + viajes["hora_retiro"].str.strip()
texto_fin = viajes["fecha_arribo"].str.strip() + " " + viajes["hora_arribo"].str.strip()
FORMATO = detectar_formato(texto_ini.sample(min(2000, len(texto_ini)), random_state=0))

viajes["inicio"] = pd.to_datetime(texto_ini, format=FORMATO, errors="coerce")   # con formato explícito es mucho más rápido
viajes["fin"] = pd.to_datetime(texto_fin, format=FORMATO, errors="coerce")
del texto_ini, texto_fin
viajes["duracion_min"] = (viajes["fin"] - viajes["inicio"]).dt.total_seconds() / 60

def norm_id(s):
    """'001' -> '1'; 'CE-273-274' -> '273-274'."""
    s = str(s).upper().strip().replace("CE-", "").replace("CE", "")
    partes = [str(int(p)) if p.isdigit() else p for p in re.split(r"[-_ ]", s) if p]
    return "-".join(partes)

# Se normalizan solo los valores distintos (unos 700) y luego se traducen: mucho más rápido que fila por fila
for col in ["est_retiro", "est_arribo"]:
    traduccion = {v: norm_id(v) for v in viajes[col].dropna().unique()}
    viajes[col] = viajes[col].map(traduccion)
```

Ahora define las reglas para excluir viajes sospechosos:

```python
n0 = len(viajes)
reglas = {
    "Fecha u hora no válida": viajes["inicio"].isna() | viajes["fin"].isna(),
    "Inicia fuera del mes del archivo (ej. 31 de diciembre)":
        viajes["inicio"].dt.to_period("M") != viajes["inicio"].dt.to_period("M").mode()[0],
    # TODO 2.1: duración menor a 1 minuto
    # TODO 2.2: duración mayor a 180 minutos
    # TODO 2.3: misma estación de retiro y arribo, y menos de 2 minutos (probable cancelación)
}
excluir = pd.Series(False, index=viajes.index)
for nombre, m in reglas.items():
    print(f"{nombre:55s}: {m.sum():>9,} ({m.mean():.2%})")
    excluir |= m
viajes = viajes[~excluir].copy()
viajes = viajes.drop(columns=["fecha_retiro", "hora_retiro", "fecha_arribo", "hora_arribo"])  # libera memoria
print(f"Viajes válidos: {len(viajes):,} de {n0:,}")
print(viajes["duracion_min"].describe(percentiles=[.5, .9, .99]).round(1))
```

**Punto de control:** la celda debe tardar menos de un minuto y el formato detectado debe interpretar el 100% de la muestra. Se excluye un porcentaje pequeño (alrededor del 1% al 3%). Si la regla de "fecha no válida" excluye casi todo, las fechas vienen en otro formato: revisa `viajes["fecha_retiro"].head()`.

**Interpreta:** ¿cuánto dura un viaje típico (mediana)? ¿Por qué un viaje de 0 minutos en la misma estación probablemente no es un viaje real?

---

### Paso 3. ¿Cuándo se usa?

```python
viajes["hora"] = viajes["inicio"].dt.hour
viajes["dia_sem"] = viajes["inicio"].dt.dayofweek
viajes["fecha"] = viajes["inicio"].dt.normalize()
viajes["laboral"] = viajes["dia_sem"] < 5

n_dias = viajes.groupby("dia_sem")["fecha"].nunique()
calor = (viajes.groupby(["dia_sem", "hora"]).size().unstack(fill_value=0)
         .reindex(columns=range(24), fill_value=0)      # ECOBICI no opera de madrugada: sin esto se recorre el eje
         .div(n_dias, axis=0))

fig, ax = plt.subplots(figsize=(11, 3.8))
im = ax.imshow(calor.values, aspect="auto", cmap="Blues")
ax.set_yticks(range(7)); ax.set_yticklabels(DIAS); ax.grid(False)
ax.set_xlabel("Hora de retiro"); ax.set_title("Viajes promedio por hora y día"); ax.grid(False)
fig.colorbar(im, ax=ax, label="Viajes por hora")
plt.show()

# TODO 3.1: gráfica de líneas con el promedio de viajes por hora, una línea para
#           entre semana y otra para fin de semana
#           Pista: viajes.groupby(["laboral", "hora"]).size().unstack(0).reindex(range(24), fill_value=0),
#           y divide cada
#           columna entre el número de días de ese tipo
```

**Punto de control:** entre semana aparecen **dos horas pico**, una en la mañana (alrededor de las 8) y otra, más alta, en la tarde (alrededor de las 18). El fin de semana tiene una sola curva al mediodía. Entre la 1 y las 4 de la mañana no hay viajes porque el sistema no opera: el mapa de calor y la gráfica de líneas deben mostrar los picos en **las mismas horas**.

**Interpreta:** ¿qué tipo de viaje explica cada pico? ¿Para qué usa la gente ECOBICI entre semana y para qué el fin de semana?

---

### Paso 4. Estaciones y coordenadas

```python
est = leer_csv(ARCHIVO_ESTACIONES)
print("Columnas:", list(est.columns))
est.head()
```

Revisa cómo se llaman las columnas del número de estación, la latitud y la longitud, y ajusta `COL_EST_ID`, `COL_LAT` y `COL_LON` del Paso 0 si hace falta.

```python
est = est.rename(columns={COL_EST_ID: "est", COL_LAT: "lat", COL_LON: "lon"})[["est", "lat", "lon"]]
est["est"] = est["est"].map(norm_id)
est = est.dropna().drop_duplicates("est")

ids = set(est["est"])
print(f"Estaciones con coordenadas: {len(est)}")
print(f"Viajes con origen ubicado: {viajes['est_retiro'].isin(ids).mean():.1%}")
print(f"Viajes con destino ubicado: {viajes['est_arribo'].isin(ids).mean():.1%}")

# TODO 4.1: muestra las 10 estaciones de los viajes que NO aparecen en 'est'
```

**Punto de control:** con el catálogo oficial de cicloestaciones del Portal de Datos Abiertos de la CDMX, el archivo tiene **989 renglones**, de los cuales **312 están vacíos** al final (se eliminan con `dropna()`), y quedan **677 estaciones** con coordenadas, incluida la **273-274 (Buenavista)**. Más del **90%** de los viajes deben ubicarse. Si sale cerca de 0%, los números de estación vienen escritos distinto en los dos archivos: compara `viajes["est_retiro"].head()` con `est["est"].head()`.

**Interpreta:** ¿qué estaciones no se encontraron? ¿Son nuevas, fusionadas (como "273-274") o están dadas de baja? ¿Cómo afecta eso al análisis?

---

### Paso 5. ¿Dónde se usa? Mapa de demanda

```python
retiros = viajes.groupby("est_retiro").size().rename("retiros")
arribos = viajes.groupby("est_arribo").size().rename("arribos")
demanda = est.set_index("est").join(retiros).join(arribos).fillna(0)
demanda["total"] = demanda["retiros"] + demanda["arribos"]

def ejes_mapa(ax):
    ax.set_aspect(1 / np.cos(np.radians(demanda["lat"].mean())))   # corrige la deformación por latitud
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")

fig, ax = plt.subplots(figsize=(8, 8))
# TODO 5.1: dibuja cada estación en (lon, lat) con un tamaño proporcional a 'total'
#           Pista: s = demanda["total"] / demanda["total"].max() * 400 + 5
# TODO 5.2: etiqueta las 5 estaciones con más demanda (ax.annotate)
ejes_mapa(ax)
plt.show()
```

**Punto de control:** la estación **273-274 (Buenavista)** debería aparecer entre las de mayor demanda: es la más usada del sistema en 2025.

**Interpreta:** ¿en qué zonas de la ciudad se concentra la demanda? ¿Por qué Buenavista? (Pista: ¿con qué otros transportes conecta?)

---

### Paso 6. Fuentes y sumideros: el problema de rebalanceo

Calcula, para cada estación, **arribos menos retiros** en la hora pico de la mañana (7 a 10 h, entre semana), por día:

```python
manana = viajes[viajes["laboral"] & viajes["hora"].between(7, 9)]
dias_lab = viajes.loc[viajes["laboral"], "fecha"].nunique()

# TODO 6.1: balance = (arribos por estación − retiros por estación) / dias_lab
#           Pista: manana.groupby("est_arribo").size().sub(manana.groupby("est_retiro").size(), fill_value=0)
bal = ...
demanda["balance_manana"] = bal.reindex(demanda.index).fillna(0)

lim = demanda["balance_manana"].abs().quantile(0.98)
fig, ax = plt.subplots(figsize=(8.5, 8))
sc = ax.scatter(demanda["lon"], demanda["lat"], c=demanda["balance_manana"], cmap="RdBu",
                norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                s=demanda["balance_manana"].abs() / lim * 250 + 10, edgecolor="#555", linewidth=0.4)
fig.colorbar(sc, ax=ax, shrink=0.7, label="Arribos − retiros por mañana")
ejes_mapa(ax); ax.set_title("Azul = se llena (sumidero) · Rojo = se vacía (fuente)")
plt.show()

# TODO 6.2: imprime las 5 estaciones que más se vacían y las 5 que más se llenan
```

**Interpreta (la pregunta central de la práctica):**
- ¿Dónde están las fuentes y dónde los sumideros? ¿Qué tipo de colonias son?
- ¿Qué pasaría en la tarde? Comprueba tu respuesta cambiando el horario a 17-19 h.
- Si nadie moviera bicis, ¿qué le pasaría al sistema después de una semana?

### Paso 6b (opcional). Mapa interactivo sobre las calles

Los mapas anteriores no muestran calles. Con `folium` se ven sobre un mapa real de la ciudad, con zoom y capas. Instálalo una vez con `%pip install folium` y reinicia el kernel.

```python
try:
    import folium
    from folium.plugins import HeatMap
except ImportError:
    folium = None
    print("Para este mapa instala folium:  %pip install folium  y reinicia el kernel.")

if folium is not None:
    centro = [demanda["lat"].mean(), demanda["lon"].mean()]
    # OpenStreetMap no requiere clave (CartoDB ahora pide una API key)
    mapa = folium.Map(location=centro, zoom_start=13, tiles="OpenStreetMap")

    # Capa 1: demanda total (tamaño del círculo)
    capa_dem = folium.FeatureGroup(name="Demanda total")
    maximo = demanda["total"].max()
    for est_id, f in demanda.iterrows():
        folium.CircleMarker(
            location=[f["lat"], f["lon"]], radius=3 + 17 * (f["total"] / maximo) ** 0.5,
            color=AZUL, weight=1, fill=True, fill_color=AZUL, fill_opacity=0.5,
            tooltip=f"Estación {est_id}: {int(f['total']):,} viajes",
            popup=folium.Popup(f"<b>Estación {est_id}</b><br>Retiros: {int(f['retiros']):,}"
                               f"<br>Arribos: {int(f['arribos']):,}", max_width=200),
        ).add_to(capa_dem)
    capa_dem.add_to(mapa)

    # Capa 2: balance de la mañana (rojo = se vacía, azul = se llena)
    capa_bal = folium.FeatureGroup(name="Balance de la mañana", show=False)
    lim_bal = demanda["balance_manana"].abs().max()
    for est_id, f in demanda.iterrows():
        b = f["balance_manana"]
        color = "#c62828" if b < 0 else "#1565c0"
        folium.CircleMarker(
            location=[f["lat"], f["lon"]], radius=2 + 18 * (abs(b) / lim_bal) ** 0.5,
            color=color, weight=1, fill=True, fill_color=color, fill_opacity=0.6,
            tooltip=f"Estación {est_id}: {b:+.1f} bicis por mañana",
        ).add_to(capa_bal)
    capa_bal.add_to(mapa)

    # Capa 3: mapa de calor
    capa_calor = folium.FeatureGroup(name="Mapa de calor", show=False)
    HeatMap(demanda[["lat", "lon", "total"]].values.tolist(), radius=18, blur=15).add_to(capa_calor)
    capa_calor.add_to(mapa)

    folium.LayerControl(collapsed=False).add_to(mapa)
    mapa.fit_bounds([[demanda["lat"].min(), demanda["lon"].min()], [demanda["lat"].max(), demanda["lon"].max()]])
    mapa.save("mapa_ecobici.html")
    print("Mapa guardado en mapa_ecobici.html (descárgalo y ábrelo en el navegador)")
    display(mapa)
```

**Interpreta:** activa la capa "Balance de la mañana" y acércate a las fuentes principales. ¿Qué hay cerca: estaciones de tren o Metro, unidades habitacionales? ¿Y cerca de los sumideros?

---

### Paso 7. Rutas, distancia y velocidad

```python
def haversine_km(lat1, lon1, lat2, lon2):
    """Distancia en línea recta sobre la superficie de la Tierra (km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

coord = est.set_index("est")[["lat", "lon"]]
v = viajes.join(coord, on="est_retiro").join(coord, on="est_arribo", rsuffix="_arr").dropna(subset=["lat", "lat_arr"])

# TODO 7.1: crea las columnas "dist_km" (con haversine_km) y "vel_kmh" (distancia / horas)
# TODO 7.2: las 10 rutas (pares origen-destino distintos) con más viajes, con su distancia
#           y la mediana de duración
# TODO 7.3: histogramas de distancia y de velocidad (solo viajes entre estaciones distintas)
# TODO 7.4: ¿qué porcentaje de viajes va a más de 25 km/h? ¿Y cuántos regresan a la misma estación?
```

**Interpreta:**
- ¿A qué velocidad típica se mueve un usuario? ¿Es competitiva contra el tráfico de la ciudad?
- La distancia es en línea recta: ¿la distancia real recorrida es mayor o menor? ¿Por qué?
- ¿Qué podría explicar los viajes a más de 25 km/h? ¿Y los que regresan a la misma estación?

---

### Paso 8. Zonas operativas con K-Means

Las coordenadas se convierten a kilómetros para que K-Means mida distancias reales:

```python
K_ZONAS = 6
coords = demanda[["lat", "lon"]].copy()
coords["lon_km"] = coords["lon"] * 111.32 * np.cos(np.radians(coords["lat"].mean()))
coords["lat_km"] = coords["lat"] * 110.57

# TODO 8.1: agrupa las estaciones en K_ZONAS zonas con KMeans(n_init=10, random_state=42)
#           usando lat_km y lon_km, y guarda la zona (1 a 6) en demanda["zona"]
# TODO 8.2: mapa de estaciones con un color por zona
# TODO 8.3: tabla por zona con: número de estaciones, viajes totales y suma de balance_manana
```

**Interpreta:** ¿qué zona tiene el mayor déficit de bicis en la mañana? ¿Por qué convertir grados a kilómetros antes de agrupar? (Pista: en la Ciudad de México, un grado de longitud no mide lo mismo que un grado de latitud.)

---

### Paso 9. Pronóstico simple de demanda

Pronostica los retiros por hora de la estación con más demanda durante la **última semana** del mes, usando las semanas anteriores:

```python
est_top = demanda["retiros"].idxmax()
serie = (viajes[viajes["est_retiro"] == est_top].set_index("inicio").resample("h").size()
         .rename("retiros").to_frame())
serie["hora"] = serie.index.hour
serie["laboral"] = serie.index.dayofweek < 5

corte = serie.index.max() - pd.Timedelta(days=7)
train, test = serie[serie.index <= corte], serie[serie.index > corte].copy()

# TODO 9.1: modelo base = promedio de retiros en train para cada (laboral, hora)
# TODO 9.2: pronóstico de test con ese promedio; calcula el error absoluto medio (MAE)
# TODO 9.3: compáralo con el modelo ingenuo "misma hora de la semana pasada"
#           Pista: serie["retiros"].shift(24 * 7)
# TODO 9.4: grafica real contra pronóstico en la última semana
```

**Interpreta:** ¿qué modelo se equivoca menos? ¿En qué horas falla más? ¿Qué datos agregarías para mejorarlo (clima, días festivos, eventos)?

---

### Paso 10. Privacidad: ¿qué tan anónimos son los datos abiertos?

Si una combinación de datos aparece **una sola vez**, quien conozca esos datos de una persona puede encontrar su viaje y saber a dónde fue.

```python
combos = {
    "estación + fecha": ["est_retiro", "fecha"],
    "+ hora": ["est_retiro", "fecha", "hora"],
    "+ hora + género": ["est_retiro", "fecha", "hora", "genero"],
    "+ hora + género + edad": ["est_retiro", "fecha", "hora", "genero", "edad"],
}
filas = []
for nombre, clave in combos.items():
    tam = viajes.groupby(clave)["inicio"].transform("size")
    filas.append({"Datos conocidos": nombre, "Viajes únicos (%)": (tam == 1).mean() * 100})
priv = pd.DataFrame(filas).set_index("Datos conocidos")
print(priv.round(1))

# TODO 10.1: gráfica de barras horizontales del porcentaje de viajes únicos
```

**Interpreta:**
- Imagina a una persona que sabe que su compañera de trabajo (34 años, mujer) toma la bici en la misma estación todas las mañanas. ¿Podría saber a dónde va?
- ¿Qué cambiarías antes de publicar estos datos? (Pistas: redondear la hora, agrupar edades en rangos, quitar el género.)

---

## 7. Actividad final: plan de rebalanceo para tu zona (sin código guía)

Cada alumno trabaja una de las 6 zonas del Paso 8 según su **número de lista**:

| Número de lista | Zona |
|---|---|
| 1, 7, 13, 19, 25, 31, 37 | 1 |
| 2, 8, 14, 20, 26, 32, 38 | 2 |
| 3, 9, 15, 21, 27, 33, 39 | 3 |
| 4, 10, 16, 22, 28, 34, 40 | 4 |
| 5, 11, 17, 23, 29, 35 | 5 |
| 6, 12, 18, 24, 30, 36 | 6 |

> **Regla:** tu zona es ((número de lista − 1) mod 6) + 1. Si tu zona tiene menos de 5 estaciones, toma también la siguiente.

Crea una sección **"Paso 11. Plan de rebalanceo"** que:

1. Calcule para cada estación de tu zona el **balance por hora** (arribos − retiros) en un día laboral promedio, de 6 a 22 h, y lo muestre en un **mapa de calor** (estaciones × horas).
2. Identifique las **3 fuentes** y los **3 sumideros** más importantes de tu zona.
3. Estime **cuántas bicis hay que mover cada mañana** y a qué hora conviene hacerlo.
4. Proponga una **ruta del camión** de rebalanceo: el orden en que visitaría las estaciones, con la distancia entre ellas calculada con `haversine_km`.
5. Estime el **costo**: supón un camión con capacidad de 30 bicis y un costo de $600 por viaje del camión. ¿Cuántos viajes y cuánto dinero al mes?
6. Compare con el **fin de semana**: ¿hace falta el mismo plan?

---

## 8. Entregables

1. **Notebook** (`.ipynb`) ejecutado de principio a fin con **Kernel → Restart Kernel and Run All Cells**, con todas las celdas de interpretación.
2. **PDF del notebook** (File → Save and Export Notebook As → PDF; si falla, exporta a HTML e imprime como PDF).
3. **Reporte para la directora de operaciones** de máximo 2 páginas con:
   - Las horas y zonas de mayor demanda.
   - El plan de rebalanceo de tu zona con su costo mensual.
   - Una recomendación sobre la privacidad de los datos abiertos, con el porcentaje de viajes únicos que encontraste.

---

## 9. Preguntas de reflexión

1. ECOBICI publica en tiempo real cuántas bicis hay en cada estación (estándar GBFS). ¿Qué decisiones se podrían tomar con esos datos que no se pueden tomar con los viajes del mes pasado? ¿Qué arquitectura usarías: Lambda o Kappa?
2. Una app de movilidad (Uber, DiDi) conoce tu ubicación cada pocos segundos. ¿Qué podría inferir de ti con un mes de datos? ¿Qué dice la ley mexicana de protección de datos personales sobre la ubicación?
3. ¿Quién debería pagar el rebalanceo: el operador, el gobierno o los usuarios (con tarifas distintas según la estación)?
4. ¿Qué otros negocios tienen el mismo problema de fuentes y sumideros? (Pista: autos compartidos, scooters, taxis.)
5. Tu pronóstico usó solo datos históricos. ¿Qué pasaría el día de un paro del Metro o de una marcha?

---

## 10. Rúbrica

| Criterio | Puntos |
|---|---|
| Pasos 0 a 2: carga, detección de columnas y limpieza | 10 |
| Pasos 3 a 5: demanda por hora, unión con estaciones y mapa | 15 |
| Paso 6: fuentes y sumideros bien interpretados | 10 |
| Pasos 7 a 9: rutas, zonas y pronóstico | 15 |
| Paso 10: análisis de privacidad | 10 |
| Actividad final: plan de rebalanceo de la zona asignada | 20 |
| Interpretaciones en cada paso | 5 |
| Reporte para la directora de operaciones | 10 |
| Preguntas de reflexión | 5 |
| **Total** | **100** |

**Penalizaciones:**
- Notebook que no corre de principio a fin: **−15**.
- No revisar el porcentaje de viajes ubicados en el mapa (Paso 4): **−5**.
- Agrupar con K-Means usando grados sin convertir a kilómetros y no justificarlo: **−3**.
- Pasos sin celda de interpretación: **−2 por paso**.
