import re
import os
import json
import time
import datetime
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="RiskQuant | Institutional Terminal",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8001").rstrip("/")
API_KEY = os.getenv("APP_API_KEY", "secret-key-etudiant-emsi")
HEADERS = {"X-API-Key": API_KEY}
CACHE_FILE = Path("last_prediction.json")
FEATURES_CSV = Path("data/processed/features.csv")
PERF_JSON = Path("metrics/performance_report.json")
TARGET_COL = "^GSPC_realized_vol"

# ------------------------------------------------------------------
# CSS INSTITUTIONNEL (DARK UNIFIE + WIDGETS LISIBLES)
# ------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #0E1117;
    --surface: #161B22;
    --surface-2: #1C2128;
    --border: #30363D;
    --text: #E6EDF3;
    --muted: #8B949E;
    --accent: #4C8DFF;
    --accent-hover: #3B7BE8;
    --pos: #2EA043;
    --neg: #F85149;
    --warn: #D29922;
    --radius: 10px;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* Expanders sidebar */
[data-testid="stSidebar"] details summary,
[data-testid="stExpander"] summary {
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 8px 10px !important;
}
[data-testid="stSidebar"] details summary *,
[data-testid="stExpander"] summary * {
    color: var(--text) !important;
}

/* Selectbox / Inputs */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="input"] input {
    background-color: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
div[data-baseweb="select"] input {
    color: var(--text) !important;
}
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li {
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
}

/* Boutons secondaires */
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* Boutons primaires */
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background-color: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-hover) !important;
}

/* Checkbox */
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] p {
    color: var(--text) !important;
}

/* Header compact */
.rq-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4px 0 12px 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 14px;
}
.rq-title {
    font-size: 26px; font-weight: 700; letter-spacing: -0.5px; color: var(--text); margin: 0;
}
.rq-subtitle { font-size: 12px; color: var(--muted); margin-top: 2px; }
.rq-status {
    display: inline-flex; align-items: center; gap: 10px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 999px; padding: 6px 14px;
    font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--text);
}
.dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--pos);
    box-shadow: 0 0 0 0 rgba(46, 160, 67, 0.7); animation: pulse 1.8s infinite;
}
.dot.offline { background: var(--neg); animation: none; }
@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(46, 160, 67, 0.7); }
    70% { box-shadow: 0 0 0 8px rgba(46, 160, 67, 0); }
    100% { box-shadow: 0 0 0 0 rgba(46, 160, 67, 0); }
}

/* KPI Cards */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 12px 0 18px 0; }
.kpi-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 14px 16px;
}
.kpi-label {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px;
    color: var(--muted); font-weight: 600;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace; font-variant-numeric: tabular-nums;
    font-size: 26px; font-weight: 600; margin-top: 6px; color: var(--text);
}
.kpi-delta { font-size: 12px; margin-top: 4px; font-weight: 600; }
.pos { color: var(--pos) !important; }
.neg { color: var(--neg) !important; }
.warn { color: var(--warn) !important; }
.muted { color: var(--muted) !important; }

/* Empty state */
.empty-state {
    background: var(--surface); border: 1px dashed var(--border);
    border-radius: var(--radius); padding: 28px; text-align: center; margin: 16px 0;
}
.empty-state h3 { color: var(--text); margin-bottom: 8px; }
.empty-state p { color: var(--muted); font-size: 14px; max-width: 720px; margin: 0 auto; }

/* Tabs */
div[data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 2px !important; }
button[data-baseweb="tab"] {
    font-size: 13px !important; font-weight: 600 !important; color: var(--muted) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
}
button[data-baseweb="tab"] p { color: inherit !important; }

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent; height: 0;}
.block-container {padding-top: 1rem !important; padding-bottom: 2rem !important; max-width: 1500px;}

        /* Fix selectbox & popover contrast */
        [data-testid="stSelectbox"] > div > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div {
            background-color: #1C2128 !important;
            color: #E6EDF3 !important;
            border-color: #30363D !important;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] div,
        [data-testid="stSelectbox"] input {
            color: #E6EDF3 !important;
            background-color: transparent !important;
        }
        [data-testid="stSelectbox"] svg {
            fill: #E6EDF3 !important;
        }
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li,
        div[data-baseweb="popover"] div[role="option"] {
            background-color: #1C2128 !important;
            color: #E6EDF3 !important;
        }
        div[data-baseweb="popover"] li:hover {
            background-color: #30363D !important;
        }
        /* Fix tab active highlight */
        div[data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #4C8DFF !important;
            height: 2px !important;
        }
        button[data-baseweb="tab"][aria-selected="true"],
        .stTabs [aria-selected="true"] {
            color: #4C8DFF !important;
        }


/* --- Override variables natives Streamlit --- */
:root, html, body, .stApp {
    --primary-color: #4C8DFF !important;
    --background-color: #0E1117 !important;
    --secondary-background-color: #161B22 !important;
    --text-color: #E6EDF3 !important;
    accent-color: #4C8DFF !important;
}

/* Checkboxes & sliders en bleu accent */
[data-testid="stCheckbox"] input,
[data-testid="stCheckbox"] span {
    accent-color: #4C8DFF !important;
}
[data-testid="stSlider"] div[role="slider"] {
    background-color: #4C8DFF !important;
}

/* Soulignement onglet actif en bleu */
div[data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #4C8DFF !important;
    height: 2px !important;
}
button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[aria-selected="true"] p {
    color: #4C8DFF !important;
}

/* Tableaux (st.dataframe) en thème sombre */
[data-testid="stDataFrame"],
[data-testid="stDataFrame"] > div,
[data-testid="stDataFrame"] canvas {
    background-color: #161B22 !important;
    color: #E6EDF3 !important;
    border: 1px solid #30363D !important;
    border-radius: 8px !important;
}
[data-testid="stDataFrame"] * {
    color: #E6EDF3 !important;
}

/* Alertes / st.info / st.success / st.warning / st.error compatibles dark */
[data-testid="stAlert"] {
    background-color: #161B22 !important;
    border: 1px solid #30363D !important;
    color: #E6EDF3 !important;
    border-radius: 8px !important;
}
[data-testid="stAlert"] * {
    color: #E6EDF3 !important;
}


/* Alertes : fond sombre + texte clair, contraste garanti (WCAG AA) */
[data-testid="stAlert"] {
    background-color: #161B22 !important;
    border: 1px solid #30363D !important;
    border-radius: 8px !important;
}
[data-testid="stAlert"] * {
    color: #E6EDF3 !important;
}
/* Bandeau succes : bordure et accent vert */
[data-testid="stAlertContentSuccess"],
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: #12261E !important;
    border-color: #2EA043 !important;
}
/* Bandeau erreur : bordure rouge */
[data-testid="stAlertContentError"],
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background-color: #2A1416 !important;
    border-color: #F85149 !important;
}
/* Bandeau info : bordure bleue */
[data-testid="stAlertContentInfo"],
[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #121D33 !important;
    border-color: #4C8DFF !important;
}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def html(block: str) -> str:
    """Nettoie un bloc HTML pour eviter tout rendu en bloc de code Markdown."""
    block = textwrap.dedent(block).strip()
    return re.sub(r"\s+", " ", block)

def call_api(method: str, endpoint: str, payload=None, timeout: int = 8):
    t0 = time.perf_counter()
    url = f"{API_URL}{endpoint}"
    try:
        if method == "GET":
            r = requests.get(url, headers=HEADERS, timeout=timeout)
        else:
            r = requests.post(url, json=payload or {}, headers=HEADERS, timeout=timeout)
        return r, (time.perf_counter() - t0) * 1000, None
    except Exception as e:
        return None, (time.perf_counter() - t0) * 1000, str(e)

def load_features() -> pd.DataFrame:
    if FEATURES_CSV.exists():
        try:
            return pd.read_csv(FEATURES_CSV, index_col=0, parse_dates=True).sort_index()
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def get_market_regime(vol: float):
    if vol < 0.12:
        return "Calme / Faible", "pos"
    if vol < 0.20:
        return "Modéré / Tension", "warn"
    return "Stress / Élevé", "neg"

def apply_dark_plotly(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        font=dict(color="#E6EDF3", family="Inter"),
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=30 if title else 15, b=10),
        legend=dict(font=dict(color="#E6EDF3"), orientation="h", y=1.05),
    )
    fig.update_xaxes(
        color="#8B949E", gridcolor="#30363D", linecolor="#30363D",
        tickfont=dict(color="#8B949E"), title_font_color="#8B949E"
    )
    fig.update_yaxes(
        color="#8B949E", gridcolor="#30363D", linecolor="#30363D",
        tickfont=dict(color="#8B949E"), title_font_color="#8B949E"
    )
    return fig

# ------------------------------------------------------------------
# HEADER & API STATUS
# ------------------------------------------------------------------
model_info, health_latency = None, None
r_health, lat_h, err_h = call_api("GET", "/health", timeout=2)
if r_health is not None and r_health.status_code == 200:
    health_latency = lat_h
    r_info, _, _ = call_api("GET", "/model-info", timeout=2)
    if r_info is not None and r_info.status_code == 200:
        model_info = r_info.json()

is_online = model_info is not None

if is_online:
    raw_ver = str(model_info.get("version", "5.1"))
    ver = raw_ver if raw_ver.startswith("v") else f"v{raw_ver}"
    status_block = f"""
    <div class="rq-status">
        <span class="dot"></span>
        <span>API {ver}</span>
        <span class="muted">·</span>
        <span>{health_latency:.0f} ms</span>
    </div>
    """
else:
    status_block = """
    <div class="rq-status">
        <span class="dot offline"></span>
        <span>API Hors-ligne</span>
    </div>
    """

header_html = f"""
<div class="rq-header">
    <div>
        <div class="rq-title">⚡ RiskQuant <span style="color:#8B949E; font-weight:400; font-size:18px;">| Institutional Terminal</span></div>
        <div class="rq-subtitle">Plateforme éducative d'aide à la décision — modèle HAR-X (HAR + VIX) · Ne constitue pas un conseil en investissement</div>
    </div>
    {status_block}
</div>
"""
st.markdown(html(header_html), unsafe_allow_html=True)

# ------------------------------------------------------------------
# MODE HORS-LIGNE
# ------------------------------------------------------------------
if not is_online:
    if CACHE_FILE.exists():
        try:
            cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            pred_c = float(cached.get("prediction", 0.0))
            regime_c, cls_c = get_market_regime(pred_c)
            st.warning(f"API hors-ligne — affichage de la dernière prédiction sauvegardée ({cached.get('date','inconnue')}).")
            offline_cards = f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Volatilité Prévue (cache)</div>
                    <div class="kpi-value {cls_c}">{pred_c*100:.2f}%</div>
                    <div class="kpi-delta muted">Régime : {regime_c}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">VIX enregistré</div>
                    <div class="kpi-value">{cached.get('vix', 0):.2f}</div>
                    <div class="kpi-delta muted">Donnée mise en cache</div>
                </div>
            </div>
            """
            st.markdown(html(offline_cards), unsafe_allow_html=True)
        except Exception:
            st.error("API hors-ligne et cache illisible.")
    else:
        st.error("API hors-ligne et aucune prédiction en cache. Démarrez l'API Docker.")
    st.stop()

# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Paramètres du Terminal")
    st.caption("Les composantes HAR (RV 1j, 5j, 21j) sont chargées depuis features.csv. Seul le VIX peut être surchargé en mode what-if.")

    with st.expander("🌐 Marché & Horizon", expanded=True):
        st.selectbox("Actif de référence", ["S&P 500 (^GSPC)"], index=0)
        st.selectbox("Horizon de prévision", ["J+1 (1 jour)"], index=0)

    with st.expander("🔬 Mode Expert (What-If)", expanded=True):
        override_vix = st.checkbox("Override VIX manuel", value=False)
        vix_user = None
        if override_vix:
            vix_user = st.slider("Niveau VIX simulé", 10.0, 80.0, 20.0, step=0.5)

    st.markdown("---")
    st.caption(f"API : {API_URL}")
    st.caption(f"Modèle : {model_info.get('model_name', 'HAR-X')}")
    if st.button("Rafraîchir la connexion", use_container_width=True):
        st.rerun()

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tabs = st.tabs([
    "Volatility Engine",
    "Portfolio Builder",
    "Market Chart",
    "Risk Management (VaR)",
    "Calendar & News",
    "Explicability & Monitoring",
])

# ==================================================================
# TAB 1
# ==================================================================
with tabs[0]:
    df_feat = load_features()
    hist_vol = df_feat[TARGET_COL].dropna() if TARGET_COL in df_feat.columns else pd.Series(dtype=float)

    col_btn1, _ = st.columns([2, 5])
    with col_btn1:
        run_analysis = st.button("Lancer l'analyse de volatilité", type="primary", use_container_width=True)

    if "pred_result" not in st.session_state and not run_analysis:
        empty_html = """
        <div class="empty-state">
            <h3>Prêt pour l'analyse de volatilité (HAR-X)</h3>
            <p>Le moteur combine la volatilité réalisée passée (<code>RV_lag0</code>, <code>RV_lag5</code>, <code>RV_lag21</code>) et le VIX temps réel.
            Cliquez sur « Lancer l'analyse de volatilité » pour obtenir la prévision J+1, l'intervalle de confiance et le régime de marché.</p>
        </div>
        """
        st.markdown(html(empty_html), unsafe_allow_html=True)
        skeleton_html = """
        <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-label">Volatilité Prévue (J+1)</div><div class="kpi-value muted">— —</div><div class="kpi-delta muted">En attente</div></div>
            <div class="kpi-card"><div class="kpi-label">VIX Actuel</div><div class="kpi-value muted">— —</div><div class="kpi-delta muted">Live Market</div></div>
            <div class="kpi-card"><div class="kpi-label">Réalisée J-1</div><div class="kpi-value muted">— —</div><div class="kpi-delta muted">features.csv</div></div>
            <div class="kpi-card"><div class="kpi-label">Régime de Marché</div><div class="kpi-value muted">— —</div><div class="kpi-delta muted">En attente</div></div>
        </div>
        """
        st.markdown(html(skeleton_html), unsafe_allow_html=True)

    if run_analysis:
        payload = {"vix": vix_user} if vix_user is not None else {}
        with st.spinner("Exécution du modèle HAR-X et récupération du VIX..."):
            res, lat, err = call_api("POST", "/predict", payload, timeout=12)
        if err or res is None or res.status_code != 200:
            st.error(f"Erreur API : {err or (res.text if res is not None else 'inconnue')}")
        else:
            data_res = res.json()
            pred = float(data_res["predicted_volatility"])
            inputs_used = data_res.get("inputs_used", {})
            vix_val = float(inputs_used.get("VIX", 0.0))
            rv0 = float(inputs_used.get("RV_lag0", 0.0))
            vix_src = "Live Market" if data_res.get("vix_source") == "live_market_data" else "Manuel (Override)"
            regime, cls = get_market_regime(pred)
            try:
                CACHE_FILE.write_text(json.dumps({
                    "prediction": pred,
                    "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "vix": vix_val,
                }, indent=2), encoding="utf-8")
            except Exception:
                pass
            st.session_state["pred_result"] = {
                "pred": pred, "vix": vix_val, "rv0": rv0, "vix_src": vix_src,
                "regime": regime, "cls": cls, "latency": lat, "inputs": inputs_used
            }

    if "pred_result" in st.session_state:
        res_s = st.session_state["pred_result"]
        pred, regime, cls = res_s["pred"], res_s["regime"], res_s["cls"]

        base_rmse = 0.0122
        if PERF_JSON.exists():
            try:
                base_rmse = float(json.loads(PERF_JSON.read_text(encoding="utf-8")).get("baseline_holdout_rmse", base_rmse))
            except Exception:
                pass
        ci = 1.96 * base_rmse

        cards_html = f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Volatilité Prévue (J+1)</div>
                <div class="kpi-value {cls}">{pred*100:.2f}%</div>
                <div class="kpi-delta muted">IC 95% : [{(pred-ci)*100:.2f}% ; {(pred+ci)*100:.2f}%]</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">VIX Actuel ({res_s['vix_src']})</div>
                <div class="kpi-value">{res_s['vix']:.2f}</div>
                <div class="kpi-delta muted">Latence : {res_s['latency']:.0f} ms</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Réalisée J-1 (RV_lag0)</div>
                <div class="kpi-value">{res_s['rv0']*100:.2f}%</div>
                <div class="kpi-delta muted">features.csv</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Régime de Marché</div>
                <div class="kpi-value {cls}">{regime}</div>
                <div class="kpi-delta muted">Seuils : &lt;12% / 12-20% / &gt;20%</div>
            </div>
        </div>
        """
        st.markdown(html(cards_html), unsafe_allow_html=True)

        if not hist_vol.empty:
            recent = hist_vol.tail(60)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=recent.index, y=recent.values * 100,
                mode="lines", name="Volatilité réalisée 21j (%)",
                line=dict(color="#4C8DFF", width=2)
            ))
            next_date = recent.index[-1] + pd.Timedelta(days=1)
            fig.add_trace(go.Scatter(
                x=[next_date], y=[pred * 100],
                mode="markers", name="Prévision J+1",
                marker=dict(
                    color="#2EA043" if pred < 0.12 else ("#D29922" if pred < 0.20 else "#F85149"),
                    size=11, symbol="diamond"
                )
            ))
            fig.add_shape(
                type="rect",
                x0=recent.index[-1], x1=next_date + pd.Timedelta(days=3),
                y0=(pred - ci) * 100, y1=(pred + ci) * 100,
                fillcolor="rgba(76, 141, 255, 0.18)", line=dict(width=0)
            )
            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Volatilité annualisée (%)",
                xaxis_rangeslider_visible=False,
            )
            apply_dark_plotly(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        summary_df = pd.DataFrame([{
            "Date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Volatilité prévue J+1 (%)": round(pred * 100, 3),
            "IC bas 95% (%)": round((pred - ci) * 100, 3),
            "IC haut 95% (%)": round((pred + ci) * 100, 3),
            "VIX utilisé": round(res_s["vix"], 2),
            "Source VIX": res_s["vix_src"],
            "RV_lag0 (%)": round(res_s["rv0"] * 100, 3),
            "Régime": regime,
        }])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Exporter le résumé (CSV)",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"riskquant_forecast_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )

# ==================================================================
# TAB 2
# ==================================================================
with tabs[1]:
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        budget = st.number_input("Capital à investir (USD)", min_value=1000, value=50000, step=1000)
    with c2:
        profile = st.selectbox("Profil de risque", ["conservative", "moderate", "aggressive"], index=1)
    with c3:
        st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
        run_alloc = st.button("Optimiser le portefeuille (Markowitz)", type="primary", use_container_width=True)

    if run_alloc:
        with st.spinner("Calcul de la frontière efficiente..."):
            res, lat, err = call_api("POST", "/allocate", {"budget": budget, "risk_profile": profile}, timeout=10)
        if err or res is None or res.status_code != 200:
            st.error(f"Erreur API allocation : {err or res.text}")
        else:
            st.session_state["alloc_result"] = res.json()

    if "alloc_result" in st.session_state:
        data = st.session_state["alloc_result"]
        alloc_cards = f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(3, 1fr);">
            <div class="kpi-card"><div class="kpi-label">Rendement Attendu</div><div class="kpi-value pos">{data['expected_annual_return']}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Volatilité Portefeuille</div><div class="kpi-value warn">{data['annual_volatility']}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Ratio de Sharpe</div><div class="kpi-value">{data['sharpe_ratio']}</div></div>
        </div>
        """
        st.markdown(html(alloc_cards), unsafe_allow_html=True)

        df_alloc = pd.DataFrame({
            "Actif": list(data["weights"].keys()),
            "Poids (%)": list(data["weights"].values()),
            "Montant (USD)": list(data["allocation_usd"].values()),
        })

        col_donut, col_table = st.columns([1, 1])
        with col_donut:
            fig_pie = px.pie(
                df_alloc, values="Montant (USD)", names="Actif", hole=0.62,
                color_discrete_sequence=["#4C8DFF", "#2EA043", "#D29922", "#A371F7", "#39C5CF", "#8B949E"]
            )
            fig_pie.update_layout(showlegend=True, margin=dict(t=20, b=20, l=10, r=10))
            apply_dark_plotly(fig_pie, height=340)
            fig_pie.update_layout(legend=dict(orientation="h", y=-0.1, font=dict(color="#E6EDF3")))
            st.plotly_chart(fig_pie, use_container_width=True)
        with col_table:
            st.dataframe(df_alloc, use_container_width=True, hide_index=True)

        prices_path = Path("data/raw/market_prices_global.csv")
        if prices_path.exists():
            try:
                df_raw = pd.read_csv(prices_path, header=[0, 1], index_col=0, parse_dates=True)
                close = df_raw["Close"].ffill().dropna()
                returns = close.pct_change().dropna()
                mean_ret = returns.mean() * 252
                cov = returns.cov() * 252
                n_assets = len(mean_ret)
                rng = np.random.default_rng(42)
                weights_rand = rng.random((1500, n_assets))
                weights_rand /= weights_rand.sum(axis=1, keepdims=True)
                port_ret = weights_rand @ mean_ret.values
                port_vol = np.sqrt(np.einsum("ij,jk,ik->i", weights_rand, cov.values, weights_rand))
                port_sharpe = (port_ret - 0.02) / np.where(port_vol == 0, 1e-9, port_vol)

                fig_ef = go.Figure()
                fig_ef.add_trace(go.Scatter(
                    x=port_vol * 100, y=port_ret * 100, mode="markers",
                    marker=dict(color=port_sharpe, colorscale="Viridis", size=5, opacity=0.65, showscale=False),
                    name="Portefeuilles simulés"
                ))
                fig_ef.add_trace(go.Scatter(
                    x=[data["annual_volatility"]], y=[data["expected_annual_return"]],
                    mode="markers+text", text=["Optimal"], textposition="top center",
                    marker=dict(color="#2EA043", size=14, symbol="star", line=dict(color="#FFFFFF", width=1)),
                    name="Portefeuille optimal"
                ))
                fig_ef.update_layout(
                    xaxis_title="Volatilité annualisée (%)",
                    yaxis_title="Rendement attendu (%)",
                )
                apply_dark_plotly(fig_ef, height=360)
                st.plotly_chart(fig_ef, use_container_width=True)
            except Exception:
                pass

# ==================================================================
# TAB 3
# ==================================================================
with tabs[2]:
    c1, c2, c3 = st.columns([2, 2, 4])
    with c1:
        actifs = ["^GSPC", "^FCHI", "GC=F", "BTC-USD", "ETH-USD", "EURUSD=X", "USDJPY=X", "CL=F"]
        actif_choisi = st.selectbox("Sélectionnez un actif", actifs, index=0)
    with c2:
        periode = st.selectbox("Période", ["3M", "6M", "1Y", "3Y", "Tout"], index=2)
    with c3:
        show_bb = st.checkbox("Bandes de Bollinger", value=False)
        show_vol = st.checkbox("Volume", value=True)

    try:
        df_raw = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        df_actif = df_raw.xs(actif_choisi, axis=1, level=1).copy().dropna()
        days_map = {"3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "Tout": len(df_actif)}
        df_actif = df_actif.tail(days_map.get(periode, 252))

        df_actif["SMA_20"] = df_actif["Close"].rolling(20).mean()
        df_actif["SMA_50"] = df_actif["Close"].rolling(50).mean()
        df_actif["BB_UP"] = df_actif["Close"].rolling(20).mean() + 2 * df_actif["Close"].rolling(20).std()
        df_actif["BB_LOW"] = df_actif["Close"].rolling(20).mean() - 2 * df_actif["Close"].rolling(20).std()

        if show_vol and "Volume" in df_actif.columns:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
            fig.add_trace(go.Candlestick(
                x=df_actif.index, open=df_actif["Open"], high=df_actif["High"],
                low=df_actif["Low"], close=df_actif["Close"], name=actif_choisi,
                increasing_line_color="#2EA043", decreasing_line_color="#F85149"
            ), row=1, col=1)
            fig.add_trace(go.Bar(x=df_actif.index, y=df_actif["Volume"], name="Volume", marker_color="#30363D"), row=2, col=1)
        else:
            fig = go.Figure(data=[go.Candlestick(
                x=df_actif.index, open=df_actif["Open"], high=df_actif["High"],
                low=df_actif["Low"], close=df_actif["Close"], name=actif_choisi,
                increasing_line_color="#2EA043", decreasing_line_color="#F85149"
            )])

        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["SMA_20"], line=dict(color="#4C8DFF", width=1.5), name="SMA 20"))
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["SMA_50"], line=dict(color="#D29922", width=1.5), name="SMA 50"))
        if show_bb:
            fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["BB_UP"], line=dict(color="#8B949E", width=1, dash="dot"), name="BB Upper"))
            fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["BB_LOW"], line=dict(color="#8B949E", width=1, dash="dot"), name="BB Lower"))

        fig.update_layout(xaxis_rangeslider_visible=False)
        apply_dark_plotly(fig, height=560)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Impossible de charger le graphique : {e}")

# ==================================================================
# TAB 4
# ==================================================================
with tabs[3]:
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        budget_risk = st.number_input("Capital exposé (USD)", min_value=1000, value=10000, step=1000)
    with c2:
        confidence = st.selectbox("Niveau de confiance", [0.90, 0.95, 0.99], index=1)
    with c3:
        st.markdown("<div style='padding-top:28px;'></div>", unsafe_allow_html=True)
        run_var = st.button("Calculer la VaR", type="primary", use_container_width=True)

    if run_var:
        with st.spinner("Calcul de la VaR et CVaR..."):
            res, lat, err = call_api("POST", "/risk", {"budget": budget_risk, "confidence_level": confidence}, timeout=10)
        if err or res is None or res.status_code != 200:
            st.error(f"Erreur API VaR : {err or res.text}")
        else:
            st.session_state["var_result"] = res.json()

    if "var_result" in st.session_state:
        data = st.session_state["var_result"]
        var_cards = f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(3, 1fr);">
            <div class="kpi-card"><div class="kpi-label">Value at Risk ({int(confidence*100)}%)</div><div class="kpi-value neg">-{data['var_usd']} $</div><div class="kpi-delta neg">-{data['var_pct']}%</div></div>
            <div class="kpi-card"><div class="kpi-label">CVaR (Expected Shortfall)</div><div class="kpi-value neg">-{data['cvar_usd']} $</div><div class="kpi-delta neg">-{data['cvar_pct']}%</div></div>
            <div class="kpi-card"><div class="kpi-label">Volatilité Quotidienne</div><div class="kpi-value">{data['predicted_volatility_daily']}%</div><div class="kpi-delta muted">Annuelle : {data['predicted_volatility_annual']}%</div></div>
        </div>
        """
        st.markdown(html(var_cards), unsafe_allow_html=True)
        st.info(f"Interprétation : {data['interpretation']}")

# ==================================================================
# TAB 5
# ==================================================================
with tabs[4]:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Prochaines annonces économiques")
        res_cal, _, err_cal = call_api("GET", "/calendar?limit=6", timeout=5)
        if err_cal or res_cal is None or res_cal.status_code != 200:
            st.warning("Calendrier indisponible.")
        else:
            events = res_cal.json()
            if not events:
                st.caption("Aucun événement à venir.")
            for ev in events:
                imp = str(ev.get("impact", "")).lower()
                badge_cls = "neg" if imp in ["high", "3"] else ("warn" if imp in ["medium", "2"] else "muted")
                badge_txt = "HIGH" if badge_cls == "neg" else ("MED" if badge_cls == "warn" else "LOW")
                card = f"""
                <div style="background:#161B22; border:1px solid #30363D; border-radius:8px; padding:10px 12px; margin-bottom:8px; display:flex; justify-content:space-between;">
                    <span><b>{ev.get('event','Événement')}</b> <span class="muted">({str(ev.get('date',''))[:10]})</span></span>
                    <span class="{badge_cls}" style="font-family:'JetBrains Mono'; font-size:11px; font-weight:600;">{badge_txt}</span>
                </div>
                """
                st.markdown(html(card), unsafe_allow_html=True)
    with col2:
        st.markdown("### Dernières actualités marchés")
        res_news, _, err_news = call_api("GET", "/news?limit=5", timeout=5)
        if err_news or res_news is None or res_news.status_code != 200:
            st.warning("Actualités indisponibles.")
        else:
            for n in res_news.json():
                title = n.get("title", "Sans titre")
                link = n.get("link", "#")
                st.markdown(f"- [{title}]({link})")

# ==================================================================
# TAB 6
# ==================================================================
with tabs[5]:
    st.subheader("Explicabilité SHAP — Modèle HAR-X")
    st.markdown("Le modèle combine `RV_lag0`, `RV_lag5`, `RV_lag21` et `VIX`. SHAP quantifie la contribution marginale de chaque variable.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Importance globale")
        p_sum = Path("plots/shap_summary.png")
        if p_sum.exists():
            st.image(str(p_sum), use_container_width=True)
        else:
            st.warning("Exécutez `python -m src.models.explain`.")
    with c2:
        st.markdown("#### Explication locale")
        p_loc = Path("plots/shap_local.png")
        if p_loc.exists():
            st.image(str(p_loc), use_container_width=True)
        else:
            st.warning("Graphique local absent.")

    st.markdown("#### Écart d'impact entre régimes (Haute vs Basse volatilité)")
    csv_candidates = [Path("plots/shap_group_difference.csv"), Path("metrics/shap_group_difference.csv")]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path:
        st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)
    else:
        st.warning("Fichier `shap_group_difference.csv` absent.")

    st.markdown("---")
    st.subheader("Monitoring de performance (60 derniers jours)")
    if PERF_JSON.exists():
        perf = json.loads(PERF_JSON.read_text(encoding="utf-8"))
        alert = bool(perf.get("alert_triggered", False))
        status_cls = "neg" if alert else "pos"
        mon_cards = f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(4, 1fr);">
            <div class="kpi-card"><div class="kpi-label">RMSE Glissant 60j</div><div class="kpi-value">{perf['rolling_rmse_60d']:.4f}</div></div>
            <div class="kpi-card"><div class="kpi-label">RMSE Référence (Holdout)</div><div class="kpi-value">{perf['baseline_holdout_rmse']:.4f}</div></div>
            <div class="kpi-card"><div class="kpi-label">Seuil d'Alerte (+25%)</div><div class="kpi-value warn">{perf['threshold_alert']:.4f}</div></div>
            <div class="kpi-card"><div class="kpi-label">Action Recommandée</div><div class="kpi-value {status_cls}" style="font-size:18px;">{perf['recommended_action']}</div></div>
        </div>
        """
        st.markdown(html(mon_cards), unsafe_allow_html=True)
        if alert:
            st.error("Alerte performance déclenchée : envisager un rollback via alias MLflow.")
        else:
            st.success("Modèle stable : conserver le champion actuel (KEEP_CHAMPION).")
    else:
        st.info("Rapport de performance absent. Exécutez `python -m src.models.monitor_performance`.")
