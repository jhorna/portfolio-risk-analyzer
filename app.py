import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Portfolio Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CSS PERSONALIZADO
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Fondo oscuro */
.stApp {
    background-color: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161b22 !important;
    border-right: 1px solid #21262d;
}
section[data-testid="stSidebar"] * {
    color: #e6edf3 !important;
}

/* Métricas KPI */
div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 16px 20px;
    transition: border-color 0.2s;
}
div[data-testid="metric-container"]:hover {
    border-color: #388bfd;
}
div[data-testid="metric-container"] label {
    color: #8b949e !important;
    font-size: 11px !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-family: 'Space Mono', monospace !important;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #e6edf3 !important;
    font-size: 26px !important;
    font-weight: 700 !important;
}
div[data-testid="metric-container"] div[data-testid="stMetricDelta"] {
    font-size: 12px !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #8b949e !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px;
    border-bottom: 2px solid transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #388bfd !important;
    border-bottom: 2px solid #388bfd !important;
}

/* Inputs y sliders */
.stSlider, .stSelectbox, .stMultiSelect, .stNumberInput {
    color: #e6edf3;
}

/* Títulos de sección */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #8b949e;
    border-bottom: 1px solid #21262d;
    padding-bottom: 8px;
    margin: 28px 0 16px 0;
}

/* Cards de info */
.info-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-left: 3px solid #388bfd;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 13px;
    color: #8b949e;
    line-height: 1.6;
}

/* Badges de ticker */
.ticker-badge {
    display: inline-block;
    background: rgba(56,139,253,0.1);
    border: 1px solid rgba(56,139,253,0.3);
    color: #388bfd;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 10px;
    border-radius: 20px;
    margin: 2px;
    letter-spacing: 1px;
}

/* Header principal */
.main-header {
    background: linear-gradient(135deg, #161b22 0%, #0d1117 100%);
    border: 1px solid #21262d;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
}

/* Alerta de error */
.stAlert {
    background: rgba(248,81,73,0.1) !important;
    border: 1px solid rgba(248,81,73,0.3) !important;
    border-radius: 8px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #21262d; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# COLORES PARA GRÁFICAS
# ─────────────────────────────────────────
PALETTE = [
    "#388bfd", "#56d364", "#f85149", "#d29922",
    "#bc8cff", "#39d353", "#ff7b72", "#ffa657",
    "#79c0ff", "#ffa198"
]

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#8b949e", size=11),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(gridcolor="#21262d", linecolor="#21262d", zerolinecolor="#21262d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#21262d", zerolinecolor="#21262d"),
    legend=dict(
        bgcolor="rgba(22,27,34,0.8)",
        bordercolor="#21262d",
        borderwidth=1,
        font=dict(size=10),
    ),
    hoverlabel=dict(
        bgcolor="#161b22",
        bordercolor="#21262d",
        font=dict(family="Inter", size=11, color="#e6edf3"),
    ),
)

# ─────────────────────────────────────────
# FUNCIONES DE CÁLCULO
# ─────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def descargar_datos(tickers: list, periodo: str) -> pd.DataFrame:
    """Descarga precios ajustados desde Yahoo Finance."""
    data = yf.download(tickers, period=periodo, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        precios = data["Close"]
    else:
        precios = data[["Close"]]
        precios.columns = tickers
    precios = precios.dropna(how="all").ffill().bfill()
    return precios


def calcular_retornos(precios: pd.DataFrame) -> pd.DataFrame:
    return np.log(precios / precios.shift(1)).dropna()


def calcular_metricas_portafolio(retornos: pd.DataFrame, pesos: np.ndarray) -> dict:
    ret_port = retornos.values @ pesos
    mu_diario = ret_port.mean()
    vol_diaria = ret_port.std(ddof=1)
    mu_anual = mu_diario * 252
    vol_anual = vol_diaria * np.sqrt(252)
    sharpe = mu_anual / vol_anual if vol_anual > 0 else 0
    sorted_r = np.sort(ret_port)
    var_hist = -np.percentile(ret_port, 5)
    var_param = -norm.ppf(0.05) * vol_diaria
    idx_es = int(len(sorted_r) * 0.05)
    es = -sorted_r[:idx_es].mean() if idx_es > 0 else var_hist

    # Max drawdown
    cum = np.exp(np.cumsum(ret_port))
    peak = np.maximum.accumulate(cum)
    dd = (peak - cum) / peak
    max_dd = dd.max()

    return {
        "ret_port": ret_port,
        "mu_diario": mu_diario,
        "vol_diaria": vol_diaria,
        "mu_anual": mu_anual,
        "vol_anual": vol_anual,
        "sharpe": sharpe,
        "var_hist": var_hist,
        "var_param": var_param,
        "es": es,
        "max_dd": max_dd,
        "cum_ret": cum,
        "drawdown": dd,
    }


def bootstrap_trayectorias(ret_port: np.ndarray, n_escenarios: int, horizonte: int, semilla: int = 42) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    indices = rng.integers(0, len(ret_port), size=(n_escenarios, horizonte))
    retornos_sample = ret_port[indices]
    trayectorias = np.exp(np.cumsum(retornos_sample, axis=1))
    inicio = np.ones((n_escenarios, 1))
    return np.hstack([inicio, trayectorias])


def calcular_correlacion(retornos: pd.DataFrame) -> pd.DataFrame:
    return retornos.corr()


def max_drawdown_serie(precios: pd.Series) -> float:
    peak = precios.cummax()
    dd = (peak - precios) / peak
    return dd.max()


# ─────────────────────────────────────────
# SIDEBAR — CONFIGURACIÓN
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuración")
    st.markdown("---")

    tickers_input = st.text_input(
        "Tickers (separados por coma)",
        value="AAPL, MSFT, AMZN, NVDA, GOOGL",
        help="Máximo 10 tickers de Yahoo Finance. Ej: AAPL, MSFT, TSLA"
    )

    periodo = st.selectbox(
        "Período histórico",
        options=["2y", "3y", "5y", "7y", "10y"],
        index=2,
        help="Cantidad de años de datos históricos a descargar"
    )

    st.markdown("---")
    st.markdown("#### 💰 Parámetros")

    capital = st.number_input(
        "Capital inicial (USD)",
        min_value=1_000,
        max_value=10_000_000,
        value=100_000,
        step=10_000,
        format="%d"
    )

    nivel_conf = st.selectbox(
        "Nivel de confianza VaR",
        options=[0.90, 0.95, 0.99],
        index=1,
        format_func=lambda x: f"{int(x*100)}%"
    )
    alpha = 1 - nivel_conf

    horizonte = st.slider(
        "Horizonte de simulación (días)",
        min_value=5, max_value=90, value=30, step=5
    )

    n_escenarios = st.select_slider(
        "Escenarios bootstrap",
        options=[500, 1000, 3000, 5000, 10000],
        value=3000
    )

    st.markdown("---")
    st.markdown("#### ⚖️ Pesos del portafolio")
    peso_tipo = st.radio(
        "Tipo de ponderación",
        ["Igual peso (1/N)", "Personalizado"],
        index=0
    )

    btn_analizar = st.button("⚡ Analizar Portafolio", type="primary", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "<div style='font-size:10px;color:#484f58;font-family:Space Mono,monospace;text-align:center'>"
        "Portfolio Risk Dashboard<br>Datos: Yahoo Finance · yfinance<br>"
        "Bootstrap VaR · Sesión 6</div>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="margin:0;font-size:28px;font-weight:800;color:#e6edf3;letter-spacing:-0.5px;">
        📊 Portfolio <span style="color:#388bfd">Risk</span> Dashboard
    </h1>
    <p style="margin:6px 0 0;color:#8b949e;font-size:13px;font-family:'Space Mono',monospace;letter-spacing:1px;">
        BOOTSTRAP VAR · MONTE CARLO · BACKTESTING · DATOS REALES YAHOO FINANCE
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# LÓGICA PRINCIPAL
# ─────────────────────────────────────────
if btn_analizar or "datos_cargados" not in st.session_state:

    tickers_raw = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    tickers_raw = list(dict.fromkeys(tickers_raw))[:10]  # deduplicar, máx 10

    if len(tickers_raw) < 1:
        st.error("⚠ Ingresa al menos 1 ticker válido.")
        st.stop()

    with st.spinner(f"Descargando datos de Yahoo Finance para {', '.join(tickers_raw)}..."):
        try:
            precios_raw = descargar_datos(tickers_raw, periodo)
        except Exception as e:
            st.error(f"Error al descargar datos: {e}")
            st.stop()

    # Filtrar tickers con datos suficientes
    tickers_validos = [t for t in tickers_raw if t in precios_raw.columns and precios_raw[t].notna().sum() > 50]
    if len(tickers_validos) < 1:
        st.error("No se encontraron datos para los tickers ingresados. Verifica los símbolos.")
        st.stop()

    precios = precios_raw[tickers_validos].dropna()
    retornos = calcular_retornos(precios)

    # Pesos
    n = len(tickers_validos)
    if peso_tipo == "Igual peso (1/N)":
        pesos = np.ones(n) / n
    else:
        st.sidebar.markdown("#### Pesos personalizados")
        pesos_raw = []
        for t in tickers_validos:
            w = st.sidebar.slider(t, 0.0, 1.0, 1.0 / n, 0.01, key=f"w_{t}")
            pesos_raw.append(w)
        total = sum(pesos_raw)
        pesos = np.array(pesos_raw) / total if total > 0 else np.ones(n) / n

    metricas = calcular_metricas_portafolio(retornos, pesos)
    trayectorias = bootstrap_trayectorias(metricas["ret_port"], n_escenarios, horizonte)
    corr_matrix = calcular_correlacion(retornos)

    st.session_state["datos_cargados"] = True
    st.session_state.update({
        "precios": precios,
        "retornos": retornos,
        "pesos": pesos,
        "tickers": tickers_validos,
        "metricas": metricas,
        "trayectorias": trayectorias,
        "corr_matrix": corr_matrix,
        "capital": capital,
        "nivel_conf": nivel_conf,
        "alpha": alpha,
        "horizonte": horizonte,
        "n_escenarios": n_escenarios,
    })

# Recuperar datos de sesión
if "datos_cargados" not in st.session_state:
    st.info("👈 Configura tu portafolio en el panel izquierdo y presiona **Analizar Portafolio**.")
    st.stop()

precios     = st.session_state["precios"]
retornos    = st.session_state["retornos"]
pesos       = st.session_state["pesos"]
tickers     = st.session_state["tickers"]
metricas    = st.session_state["metricas"]
trayectorias = st.session_state["trayectorias"]
corr_matrix = st.session_state["corr_matrix"]
capital     = st.session_state["capital"]
nivel_conf  = st.session_state["nivel_conf"]
alpha       = st.session_state["alpha"]
horizonte   = st.session_state["horizonte"]
n_escenarios = st.session_state["n_escenarios"]

ret_port = metricas["ret_port"]


# ─────────────────────────────────────────
# TICKERS ACTIVOS
# ─────────────────────────────────────────
badges = " ".join([
    f'<span class="ticker-badge">{t} ({pesos[i]*100:.0f}%)</span>'
    for i, t in enumerate(tickers)
])
st.markdown(f"<div style='margin-bottom:20px'>{badges}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────
col1, col2, col3, col4, col5, col6 = st.columns(6)

var_amt = metricas["var_hist"] * capital
es_amt  = metricas["es"] * capital

col1.metric("Retorno Anual", f"{metricas['mu_anual']*100:.2f}%",
            delta=f"{'↑' if metricas['mu_anual']>0 else '↓'} vs 0%")
col2.metric("Volatilidad Anual", f"{metricas['vol_anual']*100:.2f}%")
col3.metric("Sharpe Ratio", f"{metricas['sharpe']:.2f}",
            delta="bueno" if metricas['sharpe'] > 1 else "bajo")
col4.metric(f"VaR {int(nivel_conf*100)}% (1d)", f"-${var_amt:,.0f}",
            delta=f"{metricas['var_hist']*100:.2f}% del capital", delta_color="inverse")
col5.metric("Expected Shortfall", f"-${es_amt:,.0f}",
            delta=f"{metricas['es']*100:.2f}% del capital", delta_color="inverse")
col6.metric("Max Drawdown", f"-{metricas['max_dd']*100:.2f}%", delta_color="inverse")


# ─────────────────────────────────────────
# TABS DE ANÁLISIS
# ─────────────────────────────────────────
tabs = st.tabs([
    "📈  Precios & Retornos",
    "🎯  Riesgo VaR",
    "🚀  Simulación Bootstrap",
    "🔗  Portafolio & Correlación",
    "🔍  Backtesting",
    "📋  Estadísticas",
])


# ══════════════════════════════════════════
# TAB 1 — PRECIOS & RETORNOS
# ══════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-title">I — Evolución de precios y retornos históricos</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2])

    with col_a:
        # Precios normalizados base 100
        fig = go.Figure()
        for i, t in enumerate(tickers):
            norm_p = precios[t] / precios[t].iloc[0] * 100
            fig.add_trace(go.Scatter(
                x=precios.index, y=norm_p,
                name=t, line=dict(color=PALETTE[i % len(PALETTE)], width=1.5),
                hovertemplate=f"<b>{t}</b><br>%{{x|%Y-%m-%d}}<br>Índice: %{{y:.1f}}<extra></extra>"
            ))
        fig.update_layout(**PLOTLY_LAYOUT, title="Precios normalizados (base = 100)", height=360)
        fig.update_xaxes(title_text="Fecha")
        fig.update_yaxes(title_text="Índice")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        # Retornos anualizados por activo
        ret_anuales = {t: retornos[t].mean() * 252 * 100 for t in tickers}
        vol_anuales = {t: retornos[t].std() * np.sqrt(252) * 100 for t in tickers}
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=tickers,
            y=[ret_anuales[t] for t in tickers],
            marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(tickers))],
            name="Retorno anual %",
            hovertemplate="<b>%{x}</b><br>Retorno: %{y:.2f}%<extra></extra>"
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, title="Retorno anualizado por activo (%)", height=360)
        fig2.update_xaxes(title_text="Ticker")
        fig2.update_yaxes(title_text="Retorno (%)")
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        # Retornos diarios del portafolio
        colors_bar = ["#56d364" if r >= 0 else "#f85149" for r in ret_port]
        fig3 = go.Figure(go.Bar(
            x=retornos.index, y=ret_port * 100,
            marker_color=colors_bar, name="Retorno diario",
            hovertemplate="%{x|%Y-%m-%d}<br>Retorno: %{y:.3f}%<extra></extra>"
        ))
        fig3.update_layout(**PLOTLY_LAYOUT, title="Retornos logarítmicos diarios del portafolio", height=300)
        fig3.update_xaxes(title_text="Fecha")
        fig3.update_yaxes(title_text="Retorno log (%)")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        # Rolling volatility 30d vs 90d
        ret_series = pd.Series(ret_port, index=retornos.index)
        vol_30  = ret_series.rolling(30).std() * np.sqrt(252) * 100
        vol_90  = ret_series.rolling(90).std() * np.sqrt(252) * 100
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=vol_30.index, y=vol_30, name="Vol 30d",
            line=dict(color="#388bfd", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Vol 30d: %{y:.2f}%<extra></extra>"))
        fig4.add_trace(go.Scatter(x=vol_90.index, y=vol_90, name="Vol 90d",
            line=dict(color="#d29922", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>Vol 90d: %{y:.2f}%<extra></extra>"))
        fig4.update_layout(**PLOTLY_LAYOUT, title="Volatilidad rolling 30d vs 90d (anualizada)", height=300)
        fig4.update_xaxes(title_text="Fecha")
        fig4.update_yaxes(title_text="Volatilidad (%)")
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════
# TAB 2 — RIESGO VaR
# ══════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-title">II — Análisis de riesgo: VaR & Expected Shortfall</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        # Histograma retornos con VaR y ES
        var_line  = -metricas["var_hist"]
        es_line   = -metricas["es"]
        var_param_line = -metricas["var_param"]

        fig = go.Figure()
        # Bins
        counts, bin_edges = np.histogram(ret_port * 100, bins=60)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        colors_hist = ["#f85149" if b <= var_line * 100 else "#388bfd" for b in bin_centers]

        fig.add_trace(go.Bar(
            x=bin_centers, y=counts,
            marker_color=colors_hist, name="Distribución empírica",
            hovertemplate="Retorno: %{x:.3f}%<br>Frecuencia: %{y}<extra></extra>"
        ))

        # Overlay normal
        x_norm = np.linspace(ret_port.min() * 100, ret_port.max() * 100, 200)
        y_norm = norm.pdf(x_norm, ret_port.mean() * 100, ret_port.std() * 100)
        y_norm_scaled = y_norm * len(ret_port) * (bin_edges[1] - bin_edges[0]) * 100
        fig.add_trace(go.Scatter(
            x=x_norm, y=y_norm_scaled, name="Distribución Normal",
            line=dict(color="#bc8cff", width=2, dash="dash"),
            hovertemplate="x: %{x:.3f}%<br>Normal: %{y:.1f}<extra></extra>"
        ))

        # VaR y ES líneas
        fig.add_vline(x=var_line * 100, line_color="#f85149", line_dash="dash", line_width=2,
                      annotation_text=f"VaR {int(nivel_conf*100)}%", annotation_font_color="#f85149")
        fig.add_vline(x=es_line * 100, line_color="#d29922", line_dash="dot", line_width=2,
                      annotation_text="ES", annotation_font_color="#d29922")
        fig.add_vline(x=var_param_line * 100, line_color="#bc8cff", line_dash="longdash", line_width=1.5,
                      annotation_text="VaR Param", annotation_font_color="#bc8cff")

        fig.update_layout(**PLOTLY_LAYOUT,
                          title="Distribución de retornos: Empírica vs Normal (fat tails)",
                          height=380)
        fig.update_xaxes(title_text="Retorno diario (%)")
        fig.update_yaxes(title_text="Frecuencia")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        # Bootstrap VaR — distribución de 200 estimaciones
        n_boot = 200
        rng = np.random.default_rng(99)
        var_boot_estimates = []
        for _ in range(n_boot):
            sample = rng.choice(ret_port, size=len(ret_port), replace=True)
            var_boot_estimates.append(-np.percentile(sample, alpha * 100))

        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=np.array(var_boot_estimates) * 100,
            nbinsx=30,
            marker_color="#bc8cff",
            marker_line_color="#8b5cf6",
            marker_line_width=1,
            name="VaR bootstrap",
            hovertemplate="VaR: %{x:.3f}%<br>Frecuencia: %{y}<extra></extra>"
        ))
        fig2.add_vline(x=metricas["var_hist"] * 100, line_color="#f85149", line_dash="dash",
                       annotation_text="VaR Histórico", annotation_font_color="#f85149")
        fig2.add_vline(x=metricas["var_param"] * 100, line_color="#388bfd", line_dash="dash",
                       annotation_text="VaR Paramétrico", annotation_font_color="#388bfd")
        fig2.update_layout(**PLOTLY_LAYOUT,
                           title=f"Bootstrap VaR — Distribución de {n_boot} estimaciones",
                           height=380)
        fig2.update_xaxes(title_text="VaR diario (%)")
        fig2.update_yaxes(title_text="Frecuencia")
        st.plotly_chart(fig2, use_container_width=True)

    # Tabla comparativa VaR
    st.markdown('<div class="section-title">Comparativa de métodos VaR</div>', unsafe_allow_html=True)
    df_var = pd.DataFrame({
        "Método": ["VaR Histórico", "VaR Paramétrico (Normal)", "Expected Shortfall (CVaR)"],
        "VaR diario (%)": [
            f"{metricas['var_hist']*100:.4f}%",
            f"{metricas['var_param']*100:.4f}%",
            f"{metricas['es']*100:.4f}%",
        ],
        "VaR monetario (USD)": [
            f"${metricas['var_hist']*capital:,.0f}",
            f"${metricas['var_param']*capital:,.0f}",
            f"${metricas['es']*capital:,.0f}",
        ],
        "Descripción": [
            "Percentil empírico de retornos históricos",
            "Asume distribución Normal",
            "Pérdida esperada dado que se supera el VaR",
        ]
    })
    st.dataframe(df_var, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════
# TAB 3 — SIMULACIÓN BOOTSTRAP
# ══════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-title">III — Simulación de escenarios futuros (Bootstrap)</div>', unsafe_allow_html=True)

    # Fan chart
    percs = [5, 25, 50, 75, 95]
    perc_data = {p: np.percentile(trayectorias, p, axis=0) * capital for p in percs}
    dias = list(range(horizonte + 1))

    fig = go.Figure()

    # Banda P5-P95
    fig.add_trace(go.Scatter(
        x=dias + dias[::-1],
        y=list(perc_data[95]) + list(perc_data[5])[::-1],
        fill="toself",
        fillcolor="rgba(56,139,253,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Banda P5–P95",
        hoverinfo="skip"
    ))
    # Banda P25-P75
    fig.add_trace(go.Scatter(
        x=dias + dias[::-1],
        y=list(perc_data[75]) + list(perc_data[25])[::-1],
        fill="toself",
        fillcolor="rgba(56,139,253,0.18)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Banda P25–P75",
        hoverinfo="skip"
    ))

    colors_fan = {5: "#f85149", 25: "#d29922", 50: "#388bfd", 75: "#d29922", 95: "#f85149"}
    dashes_fan = {5: "dash", 25: "dot", 50: "solid", 75: "dot", 95: "dash"}
    widths_fan = {5: 1.5, 25: 1.5, 50: 2.5, 75: 1.5, 95: 1.5}

    for p in percs:
        fig.add_trace(go.Scatter(
            x=dias, y=perc_data[p],
            name=f"P{p}",
            line=dict(color=colors_fan[p], width=widths_fan[p], dash=dashes_fan[p]),
            hovertemplate=f"<b>P{p}</b><br>Día %{{x}}<br>${{y:,.0f}}<extra></extra>"
        ))

    fig.add_hline(y=capital, line_color="#8b949e", line_dash="dot", line_width=1,
                  annotation_text="Capital inicial", annotation_font_color="#8b949e")

    fig.update_layout(**PLOTLY_LAYOUT,
                      title=f"Fan Chart — {n_escenarios:,} trayectorias bootstrap · Percentiles P5/P25/P50/P75/P95",
                      height=420)
    fig.update_xaxes(title_text=f"Días (horizonte = {horizonte})")
    fig.update_yaxes(title_text="Valor del portafolio (USD)", tickformat="$,.0f")
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        # Distribución del valor final
        valores_finales = trayectorias[:, -1] * capital
        var_final = np.percentile(valores_finales, alpha * 100)
        es_final  = valores_finales[valores_finales <= var_final].mean()

        fig2 = go.Figure()
        counts_f, edges_f = np.histogram(valores_finales, bins=50)
        centers_f = (edges_f[:-1] + edges_f[1:]) / 2
        colores_f = ["#f85149" if c <= var_final else "#388bfd" for c in centers_f]

        fig2.add_trace(go.Bar(
            x=centers_f, y=counts_f,
            marker_color=colores_f, name="Distribución valor final",
            hovertemplate="$%{x:,.0f}<br>Frecuencia: %{y}<extra></extra>"
        ))
        fig2.add_vline(x=var_final, line_color="#f85149", line_dash="dash",
                       annotation_text=f"VaR {int(nivel_conf*100)}%\n${var_final:,.0f}",
                       annotation_font_color="#f85149")
        fig2.add_vline(x=capital, line_color="#8b949e", line_dash="dot",
                       annotation_text="Capital inicial", annotation_font_color="#8b949e")
        fig2.update_layout(**PLOTLY_LAYOUT,
                           title=f"Distribución del valor final (día {horizonte})",
                           height=360)
        fig2.update_xaxes(title_text="Valor portafolio (USD)", tickformat="$,.0f")
        fig2.update_yaxes(title_text="Frecuencia")
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        # Métricas de simulación
        prob_ganancia = (valores_finales > capital).mean() * 100
        prob_perdida  = (valores_finales < capital).mean() * 100

        st.markdown('<div class="section-title">Métricas de simulación</div>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Valor esperado (mediana)", f"${np.median(valores_finales):,.0f}")
        m2.metric("Valor esperado (media)",   f"${valores_finales.mean():,.0f}")
        m3, m4 = st.columns(2)
        m3.metric(f"VaR {int(nivel_conf*100)}% horizonte {horizonte}d", f"${var_final:,.0f}",
                  delta=f"Pérdida: ${capital-var_final:,.0f}", delta_color="inverse")
        m4.metric("Expected Shortfall (30d)", f"${es_final:,.0f}",
                  delta=f"Pérdida: ${capital-es_final:,.0f}", delta_color="inverse")
        m5, m6 = st.columns(2)
        m5.metric("Prob. de ganancia", f"{prob_ganancia:.1f}%",
                  delta="↑ favorable" if prob_ganancia > 50 else "↓ desfavorable")
        m6.metric("Escenario peor P1%", f"${np.percentile(valores_finales, 1):,.0f}")

        st.markdown(f"""
        <div class="info-card">
        <b>Interpretación del Fan Chart:</b><br>
        Con <b>{n_escenarios:,} escenarios</b> bootstrap a <b>{horizonte} días</b>,
        el portafolio tiene una mediana esperada de <b>${np.median(valores_finales):,.0f}</b>.
        Existe un <b>{prob_ganancia:.1f}%</b> de probabilidad de terminar por encima del capital inicial.
        El VaR al {int(nivel_conf*100)}% es <b>${var_final:,.0f}</b>, lo que implica una pérdida máxima
        esperada de <b>${capital - var_final:,.0f}</b> con {alpha*100:.0f}% de probabilidad.
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════
# TAB 4 — PORTAFOLIO & CORRELACIÓN
# ══════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-title">IV — Estructura y correlación del portafolio</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        # Heatmap de correlaciones
        fig = go.Figure(go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            colorscale=[
                [0.0, "#f85149"], [0.5, "#161b22"], [1.0, "#388bfd"]
            ],
            zmin=-1, zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            hovertemplate="<b>%{x} vs %{y}</b><br>Correlación: %{z:.3f}<extra></extra>",
            colorbar=dict(
                title="Corr",
                tickfont=dict(color="#8b949e", size=10),
                titlefont=dict(color="#8b949e"),
            )
        ))
        fig.update_layout(**PLOTLY_LAYOUT,
                          title="Mapa de calor de correlaciones (retornos log)",
                          height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        # Contribución al riesgo (volatilidad individual)
        vols = {t: retornos[t].std() * np.sqrt(252) * 100 for t in tickers}
        total_vol = sum(vols.values())

        fig2 = go.Figure(go.Pie(
            labels=tickers,
            values=[vols[t] for t in tickers],
            marker=dict(colors=PALETTE[:len(tickers)],
                        line=dict(color="#0d1117", width=2)),
            hovertemplate="<b>%{label}</b><br>Vol anual: %{value:.2f}%<br>Contribución: %{percent}<extra></extra>",
            textfont=dict(size=12, color="#e6edf3"),
        ))
        fig2.update_layout(**PLOTLY_LAYOUT,
                           title="Contribución al riesgo por activo (Vol anualizada)",
                           height=400)
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        # Max Drawdown por activo
        dds = {t: max_drawdown_serie(precios[t]) * 100 for t in tickers}
        fig3 = go.Figure(go.Bar(
            x=tickers,
            y=[-dds[t] for t in tickers],
            marker_color=PALETTE[:len(tickers)],
            marker_line_color="#0d1117",
            marker_line_width=1,
            hovertemplate="<b>%{x}</b><br>Max Drawdown: %{y:.2f}%<extra></extra>"
        ))
        fig3.update_layout(**PLOTLY_LAYOUT,
                           title="Máximo Drawdown histórico por activo (%)",
                           height=300)
        fig3.update_xaxes(title_text="Ticker")
        fig3.update_yaxes(title_text="Max Drawdown (%)")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        # Scatter riesgo-retorno
        ret_ind = {t: retornos[t].mean() * 252 * 100 for t in tickers}
        vol_ind = {t: retornos[t].std() * np.sqrt(252) * 100 for t in tickers}

        fig4 = go.Figure()
        for i, t in enumerate(tickers):
            fig4.add_trace(go.Scatter(
                x=[vol_ind[t]], y=[ret_ind[t]],
                mode="markers+text",
                marker=dict(size=14, color=PALETTE[i % len(PALETTE)]),
                text=[t],
                textposition="top center",
                textfont=dict(size=10, color="#e6edf3"),
                name=t,
                hovertemplate=f"<b>{t}</b><br>Volatilidad: %{{x:.2f}}%<br>Retorno: %{{y:.2f}}%<extra></extra>"
            ))
        # Portafolio
        fig4.add_trace(go.Scatter(
            x=[metricas["vol_anual"] * 100],
            y=[metricas["mu_anual"] * 100],
            mode="markers+text",
            marker=dict(size=18, color="#ffa657", symbol="star"),
            text=["Portfolio"],
            textposition="top center",
            textfont=dict(size=11, color="#ffa657"),
            name="Portafolio",
            hovertemplate="<b>Portafolio</b><br>Volatilidad: %{x:.2f}%<br>Retorno: %{y:.2f}%<extra></extra>"
        ))
        fig4.add_hline(y=0, line_color="#21262d", line_dash="dot")
        fig4.update_layout(**PLOTLY_LAYOUT,
                           title="Frontera Riesgo–Retorno",
                           height=300, showlegend=False)
        fig4.update_xaxes(title_text="Volatilidad anual (%)")
        fig4.update_yaxes(title_text="Retorno anual (%)")
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════
# TAB 5 — BACKTESTING
# ══════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-title">V — Backtesting del VaR histórico</div>', unsafe_allow_html=True)

    var_threshold = -metricas["var_hist"]
    violaciones_mask = ret_port < var_threshold
    n_violaciones = violaciones_mask.sum()
    tasa_violaciones = n_violaciones / len(ret_port) * 100
    tasa_esperada = alpha * 100

    fig = go.Figure()

    # Retornos diarios
    fig.add_trace(go.Scatter(
        x=retornos.index, y=ret_port * 100,
        name="Retorno diario",
        line=dict(color="#388bfd", width=0.8),
        hovertemplate="%{x|%Y-%m-%d}<br>Retorno: %{y:.3f}%<extra></extra>"
    ))

    # Línea VaR
    var_line_vals = np.full(len(ret_port), var_threshold * 100)
    fig.add_trace(go.Scatter(
        x=retornos.index, y=var_line_vals,
        name=f"Umbral VaR {int(nivel_conf*100)}%",
        line=dict(color="#f85149", width=1.5, dash="dash"),
        hovertemplate=f"VaR: %{{y:.3f}}%<extra></extra>"
    ))

    # Violaciones
    idx_viol = retornos.index[violaciones_mask]
    ret_viol = ret_port[violaciones_mask] * 100
    fig.add_trace(go.Scatter(
        x=idx_viol, y=ret_viol,
        mode="markers",
        name=f"Violaciones ({n_violaciones})",
        marker=dict(color="#f85149", size=7, symbol="circle",
                    line=dict(color="#ff7b72", width=1)),
        hovertemplate="%{x|%Y-%m-%d}<br><b>VIOLACIÓN: %{y:.3f}%</b><extra></extra>"
    ))

    fig.update_layout(**PLOTLY_LAYOUT,
                      title=f"Backtesting VaR {int(nivel_conf*100)}% — Violaciones vs umbral",
                      height=400)
    fig.update_xaxes(title_text="Fecha")
    fig.update_yaxes(title_text="Retorno log diario (%)")
    st.plotly_chart(fig, use_container_width=True)

    # Métricas backtesting
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Total observaciones", f"{len(ret_port):,}")
    col_b.metric("Violaciones del VaR", str(n_violaciones),
                 delta=f"{'↑ subestimado' if tasa_violaciones > tasa_esperada else '↓ conservador'}",
                 delta_color="inverse" if tasa_violaciones > tasa_esperada else "normal")
    col_c.metric("Tasa observada", f"{tasa_violaciones:.2f}%",
                 delta=f"vs {tasa_esperada:.1f}% esperado")
    col_d.metric("Ratio obs/esperado", f"{tasa_violaciones/tasa_esperada:.2f}x",
                 delta="OK" if 0.5 <= tasa_violaciones/tasa_esperada <= 1.5 else "Revisar")

    interpretacion = ""
    if tasa_violaciones > tasa_esperada * 1.5:
        interpretacion = "⚠️ **Tasa de violaciones muy superior a la esperada.** El VaR puede estar **subestimando el riesgo** real del portafolio."
    elif tasa_violaciones < tasa_esperada * 0.5:
        interpretacion = "ℹ️ **Tasa de violaciones muy inferior a la esperada.** El VaR puede ser **excesivamente conservador**."
    else:
        interpretacion = "✅ **Tasa de violaciones dentro del rango esperado.** El modelo VaR se comporta **razonablemente bien**."

    st.markdown(f'<div class="info-card">{interpretacion}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════
# TAB 6 — ESTADÍSTICAS
# ══════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-title">VI — Estadísticas individuales por activo</div>', unsafe_allow_html=True)

    from scipy.stats import skew, kurtosis as kurt

    rows = []
    for i, t in enumerate(tickers):
        r = retornos[t].dropna().values
        sorted_r = np.sort(r)
        var_t = -np.percentile(r, alpha * 100)
        dd_t = max_drawdown_serie(precios[t]) * 100
        rows.append({
            "Ticker": t,
            "Peso": f"{pesos[i]*100:.1f}%",
            "Retorno Anual": f"{r.mean()*252*100:.2f}%",
            "Volatilidad Anual": f"{r.std()*np.sqrt(252)*100:.2f}%",
            "Sharpe": f"{(r.mean()*252)/(r.std()*np.sqrt(252)):.2f}",
            f"VaR {int(nivel_conf*100)}% diario": f"{var_t*100:.3f}%",
            "Max Drawdown": f"{dd_t:.2f}%",
            "Skewness": f"{skew(r):.3f}",
            "Kurtosis exc.": f"{kurt(r, excess=True):.3f}",
            "Observaciones": len(r),
        })

    df_stats = pd.DataFrame(rows)
    st.dataframe(df_stats, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Resumen del portafolio combinado</div>', unsafe_allow_html=True)
    df_port = pd.DataFrame([{
        "Métrica": m, "Valor": v
    } for m, v in {
        "Retorno medio diario": f"{metricas['mu_diario']*100:.4f}%",
        "Retorno anualizado": f"{metricas['mu_anual']*100:.2f}%",
        "Volatilidad diaria": f"{metricas['vol_diaria']*100:.4f}%",
        "Volatilidad anualizada": f"{metricas['vol_anual']*100:.2f}%",
        "Sharpe Ratio": f"{metricas['sharpe']:.3f}",
        f"VaR Histórico {int(nivel_conf*100)}% (1d)": f"{metricas['var_hist']*100:.4f}% / ${metricas['var_hist']*capital:,.0f}",
        f"VaR Paramétrico {int(nivel_conf*100)}% (1d)": f"{metricas['var_param']*100:.4f}% / ${metricas['var_param']*capital:,.0f}",
        "Expected Shortfall (1d)": f"{metricas['es']*100:.4f}% / ${metricas['es']*capital:,.0f}",
        "Max Drawdown": f"{metricas['max_dd']*100:.2f}%",
        "Observaciones": f"{len(ret_port):,} días",
    }.items()])
    st.dataframe(df_port, use_container_width=True, hide_index=True)
