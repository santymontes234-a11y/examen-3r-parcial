from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

GRIS = "#B9C3D1"
AZUL = "#1C4C9A"
URL = "https://api.nasa.gov/neo/rest/v1/feed"
ORDEN = ["Pequeño", "Mediano", "Grande"]
SEMANAS = 4

st.set_page_config(page_title="Asteroides cercanos a la Tierra", layout="wide")
st.title("Asteroides que pasan cerca de la Tierra")
st.caption("Fuente: NASA NeoWs · últimas 4 semanas")

try:
    TOKEN = st.secrets["nasa_token"]
except Exception:
    st.error("Falta el token de la NASA. Agrégalo como nasa_token en .streamlit/secrets.toml (local) o en Secrets de Streamlit Cloud.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Consultando la API de la NASA...")
def cargar(token, hoy):
    fin = date.fromisoformat(hoy)
    filas = []
    for i in range(SEMANAS):
        fin_b = fin - timedelta(days=7 * i)
        ini_b = fin_b - timedelta(days=6)
        r = requests.get(
            URL,
            params={"start_date": ini_b.isoformat(), "end_date": fin_b.isoformat(), "api_key": token},
            timeout=20,
        )
        r.raise_for_status()
        for objetos in r.json()["near_earth_objects"].values():
            for o in objetos:
                ap = o["close_approach_data"][0]
                d = o["estimated_diameter"]["meters"]
                filas.append({
                    "id": o["id"],
                    "nombre": o["name"],
                    "fecha": ap["close_approach_date"],
                    "diametro_m": (d["estimated_diameter_min"] + d["estimated_diameter_max"]) / 2,
                    "velocidad_kms": ap["relative_velocity"]["kilometers_per_second"],
                    "distancia_lunar": ap["miss_distance"]["lunar"],
                    "peligroso": o["is_potentially_hazardous_asteroid"],
                })
    if not filas:
        return pd.DataFrame()
    df = pd.DataFrame(filas)
    for c in ["diametro_m", "velocidad_kms", "distancia_lunar"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.dropna().drop_duplicates(["id", "fecha"])
    df["clase"] = pd.cut(df["diametro_m"], [0, 50, 140, np.inf], labels=ORDEN)
    return df


try:
    datos = cargar(TOKEN, date.today().isoformat())
except requests.HTTPError as e:
    codigo = e.response.status_code if e.response is not None else ""
    st.error(f"La API de la NASA respondió con error {codigo}. Revisa que el token sea válido o intenta más tarde.")
    st.stop()
except (requests.RequestException, KeyError, ValueError):
    st.error("No se pudieron obtener los datos de la API. Revisa tu conexión e intenta de nuevo.")
    st.stop()

if datos.empty:
    st.warning("La API no devolvió asteroides para este periodo.")
    st.stop()

st.sidebar.header("Filtros")
fmin, fmax = datos["fecha"].min().date(), datos["fecha"].max().date()
rango = st.sidebar.date_input("Rango de fechas", (fmin, fmax), min_value=fmin, max_value=fmax)
clases = st.sidebar.multiselect("Tamaño", ORDEN, default=ORDEN)
vmin = float(np.floor(datos["velocidad_kms"].min()))
vmax = float(np.ceil(datos["velocidad_kms"].max()))
vel = st.sidebar.slider("Velocidad relativa (km/s)", vmin, vmax, (vmin, vmax))

if len(rango) != 2:
    st.info("Selecciona la fecha inicial y la final en la barra lateral.")
    st.stop()

f = datos[
    (datos["fecha"].dt.date >= rango[0])
    & (datos["fecha"].dt.date <= rango[1])
    & datos["clase"].isin(clases)
    & datos["velocidad_kms"].between(vel[0], vel[1])
]

if f.empty:
    st.warning("No hay asteroides con los filtros elegidos. Amplía el rango o los criterios.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Asteroides", f"{len(f):,}")
m2.metric("Potencialmente peligrosos", f"{int(f['peligroso'].sum()):,}")
m3.metric("Diámetro mediano", f"{f['diametro_m'].median():.0f} m")
m4.metric("Paso más cercano", f"{f['distancia_lunar'].min():.1f} distancias lunares")


def estilo(fig, titulo, x, y, leyenda=False):
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15)),
        xaxis_title=x,
        yaxis_title=y,
        showlegend=leyenda,
        template="plotly_white",
        margin=dict(t=70),
    )
    return fig


mediana = f["diametro_m"].median()
maximo = f["diametro_m"].max()
g1 = px.histogram(f, x="diametro_m", nbins=30, log_x=True, color_discrete_sequence=[AZUL])
estilo(
    g1,
    f"La mitad mide menos de {mediana:,.0f} m, pero hay casos extremos de {maximo:,.0f} m",
    "Diámetro estimado (m, escala logarítmica)",
    "Número de asteroides",
)

vc = f.groupby("clase", observed=True)["velocidad_kms"].median().reset_index()
top = vc.loc[vc["velocidad_kms"].idxmax()]
vc["destacado"] = np.where(vc["clase"] == top["clase"], "top", "resto")
g2 = px.bar(
    vc,
    x="clase",
    y="velocidad_kms",
    color="destacado",
    color_discrete_map={"top": AZUL, "resto": GRIS},
    category_orders={"clase": ORDEN},
)
estilo(
    g2,
    f"Los asteroides {str(top['clase']).lower()}s son los más rápidos: {top['velocidad_kms']:.1f} km/s en mediana",
    "Clase de tamaño",
    "Velocidad relativa mediana (km/s)",
)

r = np.corrcoef(np.log10(f["diametro_m"]), f["velocidad_kms"])[0, 1] if len(f) > 2 else 0.0
r = 0.0 if np.isnan(r) else r
frase = "casi no se relacionan" if abs(r) < 0.3 else "se mueven juntos"
g3 = px.scatter(
    f.assign(grupo=np.where(f["peligroso"], "Potencialmente peligroso", "Resto")),
    x="diametro_m",
    y="velocidad_kms",
    color="grupo",
    log_x=True,
    opacity=0.75,
    color_discrete_map={"Potencialmente peligroso": AZUL, "Resto": GRIS},
    hover_name="nombre",
)
estilo(
    g3,
    f"Tamaño y velocidad {frase} (correlación {r:.2f})",
    "Diámetro estimado (m, escala logarítmica)",
    "Velocidad relativa (km/s)",
    leyenda=True,
)
g3.update_layout(legend_title_text="")

diario = f.groupby("fecha").size().reset_index(name="n")
pico = diario.loc[diario["n"].idxmax()]
g4 = px.line(diario, x="fecha", y="n", markers=True, color_discrete_sequence=[AZUL])
estilo(
    g4,
    f"El pico fue el {pico['fecha']:%d/%m} con {int(pico['n'])} asteroides en un día",
    "Fecha de máximo acercamiento",
    "Asteroides por día",
)

c1, c2 = st.columns(2)
c1.plotly_chart(g1, use_container_width=True)
c2.plotly_chart(g2, use_container_width=True)
c3, c4 = st.columns(2)
c3.plotly_chart(g3, use_container_width=True)
c4.plotly_chart(g4, use_container_width=True)
