# Autopráctica 7.2: Ciencia de datos aplicada al rendimiento deportivo (StatsBomb)

**Curso:** Ciencia de Datos en el Sector Privado
**Tema:** 7.2 Rendimiento deportivo
**Modalidad:** Individual o en parejas
**Duración estimada:** 4 a 5 horas (pasos guiados: 2 horas; temporada asignada: 2 a 3 horas)
**Herramientas:** Anaconda Cloud (JupyterLab), Python, `statsbombpy`, `pandas`, `numpy`, `matplotlib`

---

## 1. Objetivo

Que el alumno construya, paso a paso, un análisis de rendimiento de un equipo de fútbol con datos de eventos para:

1. Obtener datos deportivos desde una **API** y convertirlos en tablas.
2. Medir el rendimiento con una métrica moderna: los **goles esperados (xG)**.
3. Distinguir entre **rendimiento** (las ocasiones que se generan) y **resultado** (los goles que se meten).
4. Comunicar hallazgos a un **cuerpo técnico** con gráficas claras, incluida una sobre la cancha.

---

## 2. Contexto del caso

El área de análisis de un club te contrata como científico de datos. El director deportivo pide:

> "Quiero saber si ganamos por jugar bien o por suerte. ¿Generamos más ocasiones que el rival? ¿Qué jugadores rinden por encima de lo esperado? ¿Desde dónde disparamos?"

Primero practicarás con **Argentina en el Mundial de Qatar 2022** (pasos guiados). Después aplicarás lo aprendido a **una temporada completa de liga** asignada según tu número de lista (actividad final).

---

## 3. Conceptos clave

| Concepto | Qué es |
|---|---|
| **Dato de evento** | Cada acción del partido (pase, disparo, falta, presión...) registrada con minuto, jugador y posición en la cancha |
| **xG (goles esperados)** | Probabilidad de que un disparo termine en gol, de 0 a 1. La estima un modelo con la distancia, el ángulo, la parte del cuerpo y el tipo de jugada. Un penal vale unos 0.78 xG; un disparo desde 30 metros, unos 0.03 |
| **xG a favor / en contra** | Suma del xG de los disparos propios / del rival. Mide la **calidad de las ocasiones**, no los goles |
| **Goles − xG** | Si es positivo, el jugador metió más goles de lo esperado (buena definición o suerte) |

---

## 4. Datos

**Fuente:** StatsBomb Open Data, datos gratuitos de eventos de fútbol.
https://github.com/statsbomb/open-data

Se descargan desde Python con la librería `statsbombpy`. No necesitas descargar archivos ni crear una cuenta, pero sí conexión a internet.

> **Condición de uso:** si publicas o compartes un análisis con estos datos, debes citar a StatsBomb como fuente.

---

## 5. Preparación del entorno

1. Entra a Anaconda Cloud y abre JupyterLab.
2. Crea un notebook nuevo: `Autopractica_7_2_<tu_nombre>.ipynb`.
3. Para cada paso de la sección 6:
   - Crea una **celda de Markdown** con el título del paso.
   - Crea una **celda de código**, escribe o completa el código y ejecútala.
   - Revisa el **punto de control** antes de seguir.
   - Agrega una **celda de Markdown** con tu interpretación (2 a 4 líneas).

> Las partes marcadas con `TODO` las completas tú. Conforme avances, el código viene cada vez menos completo.

---

## 6. Construcción paso a paso

### Paso 0. Instalación y librerías

En una primera celda, instala la librería (solo se hace una vez):

```python
%pip install statsbombpy
```

Después, en otra celda:

```python
import warnings
warnings.filterwarnings("ignore")   # statsbombpy avisa que usas datos públicos sin credenciales

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc, Circle
from matplotlib.lines import Line2D
from statsbombpy import sb

COMPETENCIA = "FIFA World Cup"
TEMPORADA = "2022"
EQUIPO = "Argentina"

AZUL, NARANJA, AQUA, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a94"
plt.rcParams.update({"figure.figsize": (9, 4.5), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3"})
```

**Punto de control:** la instalación termina con "Successfully installed statsbombpy" (o "Requirement already satisfied") y la segunda celda corre sin errores.

---

### Paso 1. Competencias disponibles

```python
comps = sb.competitions()
print(f"Competencias/temporadas disponibles: {len(comps)}")
comps[["competition_name", "season_name", "competition_id", "season_id"]].head(20)
```

Busca el torneo que vas a analizar y guarda sus identificadores:

```python
sel = comps[(comps["competition_name"] == COMPETENCIA) & (comps["season_name"] == TEMPORADA)]
comp_id, temp_id = int(sel["competition_id"].iloc[0]), int(sel["season_id"].iloc[0])
print(comp_id, temp_id)
```

**Punto de control:** en la lista aparece "FIFA World Cup" con temporada "2022".

**Interpreta:** ¿qué tipo de competencias ofrece StatsBomb gratis? ¿Por qué crees que una empresa regala parte de sus datos?

---

### Paso 2. Partidos y resultados del equipo

```python
partidos = sb.matches(competition_id=comp_id, season_id=temp_id)
print(f"Partidos en el torneo: {len(partidos)}")

mis = partidos[(partidos["home_team"] == EQUIPO) | (partidos["away_team"] == EQUIPO)].copy()
mis = mis.sort_values("match_date")
mis["Rival"] = np.where(mis["home_team"] == EQUIPO, mis["away_team"], mis["home_team"])

# TODO 2.1: crea las columnas "GF" (goles a favor) y "GC" (goles en contra)
#           Pista: igual que "Rival", con np.where sobre home_score y away_score

# TODO 2.2: crea la columna "Resultado" con "Ganó", "Perdió" o "Empató"
#           Pista: np.select([mis["GF"] > mis["GC"], mis["GF"] < mis["GC"]], ["Ganó", "Perdió"], "Empató")

mis[["match_date", "Rival", "GF", "GC", "Resultado"]]
```

**Punto de control:** 64 partidos en el torneo y 7 de Argentina:

| Rival | GF | GC |
|---|---|---|
| Saudi Arabia | 1 | 2 |
| Mexico | 2 | 0 |
| Poland | 2 | 0 |
| Australia | 2 | 1 |
| Netherlands | 2 | 2 |
| Croatia | 3 | 0 |
| France | 3 | 3 |

**Interpreta:** los partidos contra Países Bajos y Francia aparecen como empates aunque Argentina avanzó. ¿Por qué? ¿Qué debe saber quien analiza estos datos?

---

### Paso 3. Descarga de eventos

```python
lista = []
for _, p in mis.iterrows():
    print("Descargando:", p["Rival"])
    ev = sb.events(match_id=p["match_id"])
    ev["match_id"] = p["match_id"]
    ev["Rival"] = p["Rival"]
    lista.append(ev)
eventos = pd.concat(lista, ignore_index=True)

print(f"Eventos totales: {len(eventos):,} | columnas: {eventos.shape[1]}")
print(eventos["type"].value_counts().head(12))
```

**Punto de control:** miles de eventos por partido y más de 100 columnas. "Pass" y "Ball Receipt*" son los tipos más frecuentes.

**Interpreta:** ¿cuántos eventos hay en promedio por partido? ¿Por qué hay tantas columnas si cada evento solo usa unas cuantas?

---

### Paso 4. Disparos

Los disparos de las tandas de penales (`period == 5`) no son jugadas normales, así que se excluyen.

```python
# TODO 4.1: filtra los eventos de tipo "Shot" con period < 5 y guarda el resultado con .copy()
disparos = ...

# TODO 4.2: crea la columna booleana "Gol" (shot_outcome == "Goal")
# TODO 4.3: crea la columna booleana "Propio" (team == EQUIPO)

print(f"Disparos: {len(disparos)} | de {EQUIPO}: {disparos['Propio'].sum()} | goles: {disparos.loc[disparos['Propio'], 'Gol'].sum()}")
```

**Punto de control:** los goles de Argentina (sin tandas de penales) suman **15**, igual que la suma de la columna GF del Paso 2.

**Interpreta:** ¿qué porcentaje de los disparos de Argentina terminó en gol?

---

### Paso 5. xG a favor contra xG en contra

```python
resumen = disparos.groupby(["match_id", "Propio"])["shot_statsbomb_xg"].sum().unstack(fill_value=0)
resumen = resumen.rename(columns={True: "xG a favor", False: "xG en contra"})
resumen = mis.set_index("match_id")[["Rival", "GF", "GC"]].join(resumen)
print(resumen.round(2).to_string(index=False))

# TODO 5.1: gráfica de barras agrupadas, una pareja de barras por partido:
#           xG a favor en AZUL y xG en contra en NARANJA
#           Pista: x = np.arange(len(resumen)); ancho = 0.38
#                  ax.bar(x - ancho/2, ...) y ax.bar(x + ancho/2, ...)
#                  ax.set_xticks(x); ax.set_xticklabels(resumen["Rival"], rotation=30)
```

**Interpreta:**
- ¿En qué partidos Argentina generó más ocasiones que su rival?
- Compara el partido contra Arabia Saudita: ¿la derrota fue por jugar mal o por no concretar? Usa el xG para justificar.
- ¿En algún partido el resultado fue mejor que lo que merecía según el xG?

---

### Paso 6. Jugadores: goles reales contra goles esperados

```python
propios = disparos[disparos["Propio"]].copy()

# TODO 6.1: agrupa por "player" y calcula: Disparos (conteo), Goles (suma de Gol)
#           y xG (suma de shot_statsbomb_xg)
#           Pista: propios.groupby("player").agg(Disparos=("Gol", "size"), Goles=..., xG=...)
jug = ...

# TODO 6.2: crea la columna "Goles - xG" y quédate con los 10 jugadores de mayor xG
# TODO 6.3: gráfica de barras horizontales con Goles y xG por jugador
```

**Punto de control:** Messi aparece con su nombre completo ("Lionel Andrés Messi Cuccittini") y **7 goles**; Julián Álvarez, con **4**.

**Interpreta:** ¿quién superó por más su xG? ¿Es mejor definidor o tuvo suerte? ¿Cuántos disparos se necesitan para sacar una conclusión confiable?

---

### Paso 7. Precisión de pase

En StatsBomb, un pase **completo** tiene vacía la columna `pass_outcome`.

```python
pases = eventos[(eventos["type"] == "Pass") & (eventos["team"] == EQUIPO)].copy()

# TODO 7.1: crea la columna "Completo" con pases["pass_outcome"].isna()
# TODO 7.2: por jugador, calcula el número de pases y la precisión (promedio de Completo)
# TODO 7.3: quédate con los jugadores con 100 pases o más y grafica su precisión (%)
```

**Interpreta:** ¿quiénes tienen la precisión más alta? ¿Un defensa central y un delantero deberían compararse con la misma métrica? ¿Qué otra métrica de pase sería más justa?

---

### Paso 8. Mapa de disparos

StatsBomb usa una cancha de **120 x 80** y la columna `location` guarda `[x, y]`. Esta función dibuja la cancha:

```python
def dibujar_cancha(ax):
    c = "#9a9a94"
    ax.add_patch(Rectangle((0, 0), 120, 80, fill=False, color=c))
    ax.plot([60, 60], [0, 80], color=c)
    ax.add_patch(Circle((60, 40), 10, fill=False, color=c))
    for x0, w in [(0, 18), (102, 18)]:
        ax.add_patch(Rectangle((x0, 18), w, 44, fill=False, color=c))
    for x0, w in [(0, 6), (114, 6)]:
        ax.add_patch(Rectangle((x0, 30), w, 20, fill=False, color=c))
    ax.add_patch(Arc((108, 40), 20, 20, theta1=127, theta2=233, color=c))
    ax.set_xlim(55, 122); ax.set_ylim(82, -2)   # medio campo de ataque
    ax.set_aspect("equal"); ax.axis("off")
```

```python
# TODO 8.1: crea las columnas "x" y "y" a partir de propios["location"]
#           Pista: propios["location"].apply(lambda l: l[0])

fig, ax = plt.subplots(figsize=(11, 7))
dibujar_cancha(ax)
# TODO 8.2: dibuja los disparos SIN gol en GRIS y los goles en AZUL
#           El tamaño del punto debe depender del xG: s = xG * 900 + 20
ax.set_title(f"Mapa de disparos de {EQUIPO} (tamaño = xG)")
plt.show()
```

**Interpreta:** ¿desde qué zona salen la mayoría de los goles? ¿Vale la pena disparar desde fuera del área? Usa el tamaño de los puntos para responder.

---

### Paso 9. xG acumulado de la final

Grafica cómo se acumuló el xG de cada equipo minuto a minuto en el último partido del torneo.

```python
mid = mis["match_id"].iloc[-1]
rival = mis["Rival"].iloc[-1]
d = disparos[disparos["match_id"] == mid].sort_values(["period", "minute"])

fig, ax = plt.subplots(figsize=(10, 4.5))
for equipo, color in [(EQUIPO, AZUL), (rival, NARANJA)]:
    s = d[d["team"] == equipo]
    # TODO 9.1: arma los arreglos 'minutos' y 'acum' empezando en 0
    #           Pista: minutos = np.concatenate([[0], s["minute"].values, [120]])
    #                  acum = np.concatenate([[0], s["shot_statsbomb_xg"].cumsum().values,
    #                                         [s["shot_statsbomb_xg"].sum()]])
    # TODO 9.2: ax.step(minutos, acum, where="post", color=color, label=equipo)
ax.set_title(f"xG acumulado: {EQUIPO} vs. {rival}")
ax.set_xlabel("Minuto"); ax.set_ylabel("xG acumulado"); ax.legend(frameon=False)
plt.show()
```

**Interpreta:** ¿qué equipo dominó cada tramo del partido? ¿Hubo un momento en que el partido "cambió"? ¿El marcador final refleja lo que pasó según el xG?

---

## 7. Actividad final: analiza una temporada completa de liga

Con lo que aprendiste en los pasos 0 a 9, ahora analizarás **una temporada completa de liga**. Cada alumno trabaja una temporada distinta según su **número de lista**.

### 7.1 Tu temporada asignada

| Tu número de lista | Liga | Temporada | Partidos | competition_id | season_id |
|---|---|---|---|---|---|
| 1, 6, 11, 16, 21, 26, 31, 36... | Serie A (Italia) | 2015/2016 | 380 | 12 | 27 |
| 2, 7, 12, 17, 22, 27, 32, 37... | La Liga (España) | 2015/2016 | 380 | 11 | 27 |
| 3, 8, 13, 18, 23, 28, 33, 38... | Premier League (Inglaterra) | 2015/2016 | 380 | 2 | 27 |
| 4, 9, 14, 19, 24, 29, 34, 39... | Ligue 1 (Francia) | 2015/2016 | 377 | 7 | 27 |
| 5, 10, 15, 20, 25, 30, 35, 40... | Liga F (España, femenil) | 2023/2024 | 240 | 182 | 281 |

> **Regla:** tu liga es la fila número ((número de lista − 1) mod 5) + 1. Por ejemplo, el alumno 12 tiene la fila 2 (La Liga).

### 7.2 Tus dos equipos

- **Equipo A:** el **campeón** de tu temporada (el primer lugar de la tabla del Paso 10).
- **Equipo B:** el equipo que terminó en la posición **(número de lista ÷ 5, redondeado hacia arriba) + 1**.

| Número de lista | Posición del Equipo B |
|---|---|
| 1 a 5 | 2.º lugar |
| 6 a 10 | 3.er lugar |
| 11 a 15 | 4.º lugar |
| 16 a 20 | 5.º lugar |
| 21 a 25 | 6.º lugar |
| 26 a 30 | 7.º lugar |
| 31 a 35 | 8.º lugar |
| 36 a 40 | 9.º lugar |

Así, cada alumno compara al campeón con un equipo diferente.

### Paso 10. Tabla de posiciones

Crea una celda nueva con los identificadores de tu temporada y calcula la tabla con los marcadores de todos los partidos:

```python
COMP_ID, SEASON_ID = 2, 27   # TODO: cambia por los de tu temporada asignada

partidos_liga = sb.matches(competition_id=COMP_ID, season_id=SEASON_ID)
print(f"Partidos: {len(partidos_liga)}")

# Cada partido genera dos filas: una para el local y otra para el visitante
filas = []
for _, p in partidos_liga.iterrows():
    filas.append({"Equipo": p["home_team"], "GF": p["home_score"], "GC": p["away_score"]})
    filas.append({"Equipo": p["away_team"], "GF": p["away_score"], "GC": p["home_score"]})
t = pd.DataFrame(filas)
t["PJ"] = 1
t["G"] = (t["GF"] > t["GC"]).astype(int)
t["E"] = (t["GF"] == t["GC"]).astype(int)
t["P"] = (t["GF"] < t["GC"]).astype(int)

tabla = t.groupby("Equipo")[["PJ", "G", "E", "P", "GF", "GC"]].sum()
tabla["DG"] = tabla["GF"] - tabla["GC"]
tabla["Pts"] = 3 * tabla["G"] + tabla["E"]
tabla = tabla.sort_values(["Pts", "DG", "GF"], ascending=False)
tabla.insert(0, "Pos", range(1, len(tabla) + 1))
tabla
```

**Punto de control:** el primer lugar debe ser el campeón real de esa temporada: Juventus (Serie A), Barcelona (La Liga), Leicester City (Premier League), Paris Saint-Germain (Ligue 1) o Barcelona (Liga F). Los nombres pueden venir escritos de otra forma en StatsBomb; úsalos tal como aparecen en la tabla. En Ligue 1 faltan 3 partidos, así que los puntos pueden no coincidir exactamente con la tabla oficial.

### Paso 11. Análisis de tus dos equipos (sin código guía)

1. **Descarga los eventos** de todos los partidos de tu Equipo A y tu Equipo B (38 partidos cada uno; 30 en Liga F), reutilizando el código del Paso 3. La descarga tarda varios minutos, así que **guárdalos en un archivo** para no repetirla:
   ```python
   eventos.to_pickle("eventos_equipoA.pkl")        # guardar
   eventos = pd.read_pickle("eventos_equipoA.pkl") # volver a cargar
   ```
2. **Repite los pasos 4 a 8** para cada equipo: disparos, xG por partido, jugadores (goles contra xG), precisión de pase y mapa de disparos.
3. Como son 38 partidos, en lugar de barras por partido haz una **gráfica de línea de la temporada**: goles acumulados contra xG acumulado a favor, jornada por jornada. Así verás en qué momento el equipo empezó a rendir por encima o por debajo de lo esperado.
4. Construye una **tabla comparativa A contra B** con: posición, puntos, goles a favor y en contra, xG a favor y en contra **por partido**, diferencia goles − xG, precisión de pase del equipo y los 3 jugadores con más xG.
5. Responde:
   - ¿El campeón ganó por rendimiento (más xG que todos) o por eficiencia/suerte (más goles que xG)?
   - ¿Tu Equipo B mereció más o menos puntos según el xG?
   - ¿Qué jugador de cada equipo rindió más por encima de lo esperado? ¿Fue suerte o calidad?

> **Si te tocó la Premier League 2015/2016:** el Leicester City fue campeón con 5,000 a 1 en las casas de apuestas al inicio de la temporada. Es uno de los casos más estudiados del análisis deportivo: ¿qué dicen los datos sobre su título?

---

## 8. Entregables

1. **Notebook** (`.ipynb`) ejecutado de principio a fin con **Kernel → Restart Kernel and Run All Cells**, con todas las celdas de interpretación.
2. **PDF del notebook** (File → Save and Export Notebook As → PDF; si falla, exporta a HTML e imprime como PDF).
3. **Reporte para el cuerpo técnico** de máximo 2 páginas sobre **tu temporada asignada** con:
   - ¿El campeón ganó por rendimiento o por suerte? Justifica con xG.
   - La comparación entre tu Equipo A y tu Equipo B, con la tabla comparativa.
   - Los 3 jugadores más destacados según los datos y por qué.
   - Una recomendación táctica para tu Equipo B basada en su mapa de disparos.

---

## 9. Preguntas de reflexión

1. El xG lo calcula un modelo de StatsBomb que no conocemos por dentro. ¿Qué riesgos tiene basar decisiones de fichajes en una métrica de caja negra?
2. ¿Qué decisiones de negocio toma un club con estos datos (fichajes, salarios, táctica, venta de jugadores)?
3. Con 7 partidos, ¿se puede saber si un jugador es buen definidor? ¿Cambia tu respuesta con los 38 partidos de una liga?
4. Los clubes también miden datos biométricos de sus jugadores (GPS, ritmo cardiaco, sueño). ¿De quién son esos datos: del club o del jugador?
5. ¿Qué arquitectura de datos (Lambda o Kappa) necesitaría un club para analizar un partido **en vivo**?

---

## 10. Rúbrica

| Criterio | Puntos |
|---|---|
| Pasos 0 a 3: datos obtenidos de la API y resultados correctos | 10 |
| Pasos 4 y 5: disparos y xG por partido, con gráfica | 10 |
| Pasos 6 y 7: análisis de jugadores (xG y pases) | 10 |
| Pasos 8 y 9: mapa de disparos y xG acumulado | 10 |
| Paso 10: tabla de posiciones de la temporada asignada | 5 |
| Paso 11: análisis y comparación del Equipo A y el Equipo B | 25 |
| Interpretaciones en cada paso | 10 |
| Reporte para el cuerpo técnico | 15 |
| Preguntas de reflexión | 5 |
| **Total** | **100** |

**Penalizaciones:**
- Notebook que no corre de principio a fin: **−15**.
- Pasos sin celda de interpretación: **−2 por paso**.
- Incluir las tandas de penales en el xG: **−5**.
- No citar a StatsBomb como fuente en el reporte: **−5**.
