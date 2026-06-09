# ==============================================================
# Dashboard Streamlit para TFM - Gestión Predictiva de Activos WMS
# Autor: Proyecto TFM WMS
# Objetivo: visualizar KPIs, clústeres K-Means y semáforo de riesgo
# ============================================================== 

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------------------
# Configuración general
# --------------------------------------------------------------
st.set_page_config(
    page_title="TFM WMS | Gestión Predictiva de Activos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------------
# Estilos CSS
# --------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #17324D;
        margin-bottom: 0px;
    }
    .subtitle {
        font-size: 17px;
        color: #52616B;
        margin-top: 0px;
    }
    .metric-card {
        padding: 18px;
        border-radius: 16px;
        background-color: #F7F9FB;
        border: 1px solid #E3E8EF;
        box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    }
    .cluster-card {
        padding: 18px;
        border-radius: 18px;
        background-color: white;
        border: 1px solid #E3E8EF;
        box-shadow: 0 2px 7px rgba(0,0,0,0.06);
        min-height: 185px;
    }
    .green-box {border-left: 8px solid #2E7D32;}
    .yellow-box {border-left: 8px solid #F9A825;}
    .red-box {border-left: 8px solid #C62828;}
    .small-text {font-size: 13px; color: #5F6C72;}
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------------------
# Funciones auxiliares
# --------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def format_money(value):
    try:
        return f"${value:,.0f}"
    except Exception:
        return "N/D"


def classify_risk(row):
    """Semáforo basado en reglas de negocio del TFM."""
    dep = row.get("depreciation_pct", 0)
    stag = row.get("stagnation_time_days", 0)
    target = row.get("target_needs_repair", 0)

    if target == 1 or dep >= 100:
        return "🔴 Crítico"
    elif stag >= 180 or dep >= 70:
        return "🟡 Alerta"
    else:
        return "🟢 Saludable"


def run_kmeans(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    features = [
        "price",
        "asset_current_age_days",
        "depreciation_pct",
        "stagnation_time_days"
    ]
    data = df.copy()
    available = [c for c in features if c in data.columns]
    X = data[available].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    data["cluster"] = model.fit_predict(X_scaled)
    return data


def label_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Etiqueta los clústeres según las medias obtenidas."""
    summary = df.groupby("cluster")[[
        "asset_current_age_days", "depreciation_pct", "stagnation_time_days", "price"
    ]].mean()

    # Identificar perfiles de forma automática
    zombie_cluster = summary["stagnation_time_days"].idxmax()
    critical_cluster = summary.drop(index=zombie_cluster)["depreciation_pct"].idxmax()
    healthy_cluster = [c for c in summary.index if c not in [zombie_cluster, critical_cluster]][0]

    mapping = {
        healthy_cluster: "C0 | Activos saludables",
        critical_cluster: "C1 | Activos críticos",
        zombie_cluster: "C2 | Activos zombis"
    }
    risk_color = {
        healthy_cluster: "Verde",
        critical_cluster: "Rojo",
        zombie_cluster: "Amarillo"
    }
    data = df.copy()
    data["cluster_profile"] = data["cluster"].map(mapping)
    data["cluster_risk"] = data["cluster"].map(risk_color)
    return data

# --------------------------------------------------------------
# Carga de datos
# --------------------------------------------------------------
st.markdown('<p class="main-title">Dashboard TFM WMS: Gestión Predictiva de Activos</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Segmentación K-Means, KPIs financieros y semáforo de riesgo para soporte a decisiones de mantenimiento, reemplazo y reasignación.</p>', unsafe_allow_html=True)

DATA_PATH = "wms_dataset_transformed.csv"
df = load_data(DATA_PATH)
df = run_kmeans(df, k=3)
df = label_clusters(df)
df["risk_level"] = df.apply(classify_risk, axis=1)

# --------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------
st.sidebar.header("Filtros de análisis")

cluster_options = sorted(df["cluster_profile"].unique())
selected_clusters = st.sidebar.multiselect(
    "Selecciona clústeres",
    cluster_options,
    default=cluster_options
)

risk_options = sorted(df["risk_level"].unique())
selected_risk = st.sidebar.multiselect(
    "Nivel de riesgo",
    risk_options,
    default=risk_options
)

price_min, price_max = float(df["price"].min()), float(df["price"].max())
price_range = st.sidebar.slider(
    "Rango de precio",
    min_value=price_min,
    max_value=price_max,
    value=(price_min, price_max)
)

filtered = df[
    (df["cluster_profile"].isin(selected_clusters)) &
    (df["risk_level"].isin(selected_risk)) &
    (df["price"].between(price_range[0], price_range[1]))
].copy()

# --------------------------------------------------------------
# KPIs principales
# --------------------------------------------------------------
st.subheader("1. KPIs ejecutivos del inventario")

critical_value = filtered.loc[filtered["risk_level"].str.contains("Crítico"), "price"].sum()
zombie_value = filtered.loc[filtered["cluster_profile"].str.contains("zombis"), "price"].sum()
avg_depreciation = filtered["depreciation_pct"].mean()
total_assets = len(filtered)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Activos analizados", f"{total_assets:,}")
col2.metric("Valor total en riesgo", format_money(critical_value))
col3.metric("Capital inmovilizado", format_money(zombie_value))
col4.metric("Depreciación promedio", f"{avg_depreciation:.1f}%")

# --------------------------------------------------------------
# Tarjetas de clúster
# --------------------------------------------------------------
st.subheader("2. Perfiles estratégicos de clúster")

cluster_stats = filtered.groupby("cluster_profile").agg(
    activos=("asset_tag_", "count"),
    precio_promedio=("price", "mean"),
    edad_media=("asset_current_age_days", "mean"),
    depreciacion_media=("depreciation_pct", "mean"),
    estancamiento_medio=("stagnation_time_days", "mean")
).reset_index()

cards = st.columns(3)
for idx, row in cluster_stats.iterrows():
    profile = row["cluster_profile"]
    if "saludables" in profile:
        css = "green-box"
        interpretation = "Base operativa estable; baja prioridad de intervención."
    elif "críticos" in profile:
        css = "red-box"
        interpretation = "Prioridad de reemplazo o mantenimiento predictivo."
    else:
        css = "yellow-box"
        interpretation = "Oportunidad de reasignación antes de nuevas compras."

    with cards[idx % 3]:
        st.markdown(
            f"""
            <div class="cluster-card {css}">
                <h3>{profile}</h3>
                <p><b>Activos:</b> {int(row['activos']):,}</p>
                <p><b>Precio promedio:</b> {format_money(row['precio_promedio'])}</p>
                <p><b>Edad media:</b> {row['edad_media']:.0f} días</p>
                <p><b>Depreciación:</b> {row['depreciacion_media']:.1f}%</p>
                <p class="small-text">{interpretation}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# --------------------------------------------------------------
# Visualizaciones
# --------------------------------------------------------------
st.subheader("3. Visualizaciones analíticas")

tab1, tab2, tab3, tab4 = st.tabs([
    "Comparación de clústeres", "Dispersión K-Means", "Semáforo de riesgo", "Tabla de datos"
])

with tab1:
    metric = st.selectbox(
        "Variable a comparar",
        ["asset_current_age_days", "depreciation_pct", "stagnation_time_days", "price"],
        format_func=lambda x: {
            "asset_current_age_days": "Edad actual del activo (días)",
            "depreciation_pct": "Depreciación (%)",
            "stagnation_time_days": "Tiempo de estancamiento (días)",
            "price": "Precio"
        }[x]
    )

    summary_plot = filtered.groupby("cluster_profile")[metric].agg(["mean", "std"]).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=summary_plot["cluster_profile"],
        y=summary_plot["mean"],
        error_y=dict(type="data", array=summary_plot["std"].fillna(0)),
        name="Media ± DE"
    ))
    fig.update_layout(
        title="Media y desviación estándar por clúster",
        xaxis_title="Clúster",
        yaxis_title=metric,
        height=480
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig_scatter = px.scatter(
        filtered,
        x="asset_current_age_days",
        y="depreciation_pct",
        size="price",
        color="cluster_profile",
        hover_data=["asset_tag_", "description", "price", "stagnation_time_days", "risk_level"],
        title="Segmentación K-Means: edad vs depreciación"
    )
    fig_scatter.update_layout(height=550)
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    risk_count = filtered["risk_level"].value_counts().reset_index()
    risk_count.columns = ["risk_level", "count"]
    fig_risk = px.pie(
        risk_count,
        names="risk_level",
        values="count",
        title="Distribución de activos por semáforo de riesgo",
        hole=0.42
    )
    st.plotly_chart(fig_risk, use_container_width=True)

with tab4:
    cols_to_show = [
        "asset_tag_", "description", "price", "asset_current_age_days",
        "depreciation_pct", "stagnation_time_days", "cluster_profile", "risk_level",
        "target_needs_repair"
    ]
    st.dataframe(filtered[cols_to_show], use_container_width=True, height=480)

# --------------------------------------------------------------
# Tabla académica de medias y desviaciones estándar
# --------------------------------------------------------------
st.subheader("4. Tabla académica: media ± desviación estándar")

academic_table = filtered.groupby("cluster_profile").agg({
    "asset_current_age_days": ["mean", "std"],
    "depreciation_pct": ["mean", "std"],
    "stagnation_time_days": ["mean", "std"],
    "price": ["mean", "std"],
    "asset_tag_": "count"
})
academic_table.columns = [
    "Edad media", "Edad DE", "Depreciación media", "Depreciación DE",
    "Estancamiento medio", "Estancamiento DE", "Precio medio", "Precio DE",
    "N activos"
]
st.dataframe(academic_table.round(2), use_container_width=True)

# --------------------------------------------------------------
# Interpretación académica
# --------------------------------------------------------------
st.subheader("5. Interpretación para el TFM")

st.info(
    "El análisis de clústeres evidencia que la diferenciación estratégica del inventario no depende únicamente del valor económico, "
    "sino de la interacción entre antigüedad, depreciación acumulada y tiempo de estancamiento. "
    "Esto permite priorizar reemplazos, identificar activos infrautilizados y respaldar decisiones presupuestarias basadas en datos."
)

st.markdown(
    """
    **Lectura ejecutiva:**
    - **C0 | Activos saludables:** activos con menor envejecimiento y menor depreciación relativa.
    - **C1 | Activos críticos:** activos con alta antigüedad y depreciación, candidatos a mantenimiento predictivo o sustitución.
    - **C2 | Activos zombis:** activos con alto estancamiento, útiles para estrategias de reasignación y reducción de compras redundantes.
    """
)
