import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import datetime
from pathlib import Path

st.set_page_config(page_title="RiskQuant | Terminal", page_icon="⚡", layout="wide")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": "secret-key-etudiant-emsi"}
CACHE_FILE = Path("last_prediction.json")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .kpi-card {
        background: linear-gradient(135deg, #1E2329 0%, #161A1E 100%);
        border-radius: 12px; padding: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.4);
        border: 1px solid #2D333B; text-align: center; margin-bottom: 20px;
    }
    .kpi-title { color: #8B949E; font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }
    .kpi-value { color: #FAFAFA; font-size: 32px; font-weight: 700; margin-top: 10px; }
    [data-testid="stSidebar"] { background-color: #161A1E; border-right: 1px solid #2D333B; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

col_logo, col_status = st.columns([8, 2])
with col_logo:
    st.markdown("<h1 style='margin-bottom: 0;'>⚡ RiskQuant <span style='color:#8B949E; font-size:20px; font-weight:400;'>| Institutional Terminal</span></h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8B949E; font-size: 14px;'>Plateforme éducative d'aide à la décision et de gestion des risques.</p>", unsafe_allow_html=True)

try:
    model_info = requests.get(f"{API_URL}/model-info", timeout=2).json()
    col_status.success(f"🟢 API Connectée | v{model_info['version']}")
    is_offline = False
except:
    col_status.error("🔴 API Hors-ligne")
    is_offline = True

if is_offline:
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r") as f:
            cached_data = json.load(f)
        st.warning(f"Mode Hors-Ligne : Dernière prédiction sauvegardée le {cached_data.get('date', 'inconnue')}")
        st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Volatilité prévue (Cache)</div><div class='kpi-value'>{cached_data['prediction']*100:.2f}%</div></div>", unsafe_allow_html=True)
    else:
        st.error("Aucune donnée en cache. Veuillez démarrer l'API.")
    st.stop()

st.markdown("---")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📉 Volatility Engine",
    "💼 Portfolio Builder",
    "📊 Market Chart",
    "🛡️ Risk Management (VaR)",
    "📅 Economic Calendar & News",
    "🔍 Explicabilité (SHAP)"
])

with tab1:
    st.sidebar.markdown("### ⚙️ Moteur de Prédiction")
    override_vix = st.sidebar.checkbox("Mode Expert (Override VIX)")
    vix_user = None
    if override_vix:
        vix_user = st.sidebar.slider("Forcer le VIX", 10.0, 80.0, 20.0, step=1.0)

    if st.button("Lancer l'analyse de volatilité", type="primary", use_container_width=True):
        payload = {"vix": vix_user} if vix_user else {}
        with st.spinner("Calcul des modèles HAR-X en cours..."):
            res = requests.post(f"{API_URL}/predict", json=payload, headers=HEADERS, timeout=10)
        if res.status_code == 200:
            data_res = res.json()
            pred = data_res["predicted_volatility"]
            vix_source = "Live Market" if data_res["vix_source"] == "live_market_data" else "Manuel"
            with open(CACHE_FILE, "w") as f:
                json.dump({"prediction": pred, "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "vix": data_res['inputs_used']['VIX']}, f)
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Volatilité Prévue (J+1)</div><div class='kpi-value'>{pred*100:.2f}%</div></div>", unsafe_allow_html=True)
            with c2:
                st.markdown(f"<div class='kpi-card'><div class='kpi-title'>VIX Actuel ({vix_source})</div><div class='kpi-value'>{data_res['inputs_used']['VIX']:.2f}</div></div>", unsafe_allow_html=True)
            with c3:
                st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Réalisée J-1</div><div class='kpi-value'>{data_res['inputs_used']['RV_lag0']*100:.2f}%</div></div>", unsafe_allow_html=True)
            if pred > 0.20:
                st.error("🚨 **Risque ÉLEVÉ** : La volatilité attendue est supérieure à 20%.")
            elif pred > 0.12:
                st.warning("⚠️ **Risque MODÉRÉ** : La volatilité se situe entre 12% et 20%.")
            else:
                st.success("✅ **Risque FAIBLE** : La volatilité attendue est inférieure à 12%.")
        else:
            st.error(f"Erreur : {res.text}")

with tab2:
    st.sidebar.markdown("### 💼 Allocation")
    col1, col2 = st.columns(2)
    with col1: budget = st.number_input("Capital à investir (USD)", min_value=1000, value=50000, step=1000)
    with col2: profile = st.selectbox("Profil de risque", ["conservative", "moderate", "aggressive"], index=1)
    if st.button("Optimiser le portefeuille (Markowitz)", type="primary", use_container_width=True):
        res = requests.post(f"{API_URL}/allocate", json={"budget": budget, "risk_profile": profile}, headers=HEADERS, timeout=5)
        if res.status_code == 200:
            data = res.json()
            c1, c2, c3 = st.columns(3)
            with c1: st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Rendement Attendu</div><div class='kpi-value'>{data['expected_annual_return']}%</div></div>", unsafe_allow_html=True)
            with c2: st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Volatilité Portefeuille</div><div class='kpi-value'>{data['annual_volatility']}%</div></div>", unsafe_allow_html=True)
            with c3: st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Ratio de Sharpe</div><div class='kpi-value'>{data['sharpe_ratio']}</div></div>", unsafe_allow_html=True)
            df_alloc = pd.DataFrame({"Actif": list(data["weights"].keys()), "Poids (%)": list(data["weights"].values()), "Montant (USD)": list(data["allocation_usd"].values())})
            c_graph, c_table = st.columns([1, 1])
            with c_graph:
                fig = px.pie(df_alloc, values='Montant (USD)', names='Actif', hole=0.6, color_discrete_sequence=px.colors.sequential.Teal)
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#FAFAFA"), showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
                st.plotly_chart(fig, use_container_width=True)
            with c_table:
                st.dataframe(df_alloc, use_container_width=True, hide_index=True)
        else:
            st.error(f"Erreur : {res.text}")

with tab3:
    actifs = ["^GSPC", "^FCHI", "GC=F", "BTC-USD", "ETH-USD", "EURUSD=X", "USDJPY=X", "CL=F"]
    actif_choisi = st.selectbox("Sélectionnez un actif", actifs)
    try:
        df_raw = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        df_actif = df_raw.xs(actif_choisi, axis=1, level=1).copy()
        df_actif['SMA_20'] = df_actif['Close'].rolling(window=20).mean()
        df_actif['SMA_50'] = df_actif['Close'].rolling(window=50).mean()
        fig = go.Figure(data=[go.Candlestick(x=df_actif.index, open=df_actif['Open'], high=df_actif['High'], low=df_actif['Low'], close=df_actif['Close'], name=actif_choisi, increasing_line_color='#00E676', decreasing_line_color='#FF5252')])
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif['SMA_20'], line=dict(color='#FFD700', width=1.5), name='SMA 20'))
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif['SMA_50'], line=dict(color='#00B0FF', width=1.5), name='SMA 50'))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#8B949E"), xaxis_rangeslider_visible=False, height=600, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Erreur : {e}")

with tab4:
    st.sidebar.markdown("### 🛡️ Value at Risk")
    col1, col2 = st.columns(2)
    with col1: budget_risk = st.number_input("Capital exposé (USD)", min_value=1000, value=10000, step=1000)
    with col2: confidence = st.selectbox("Niveau de confiance", [0.90, 0.95, 0.99], index=1)
    if st.button("Calculer la VaR", type="primary", use_container_width=True):
        res = requests.post(f"{API_URL}/risk", json={"budget": budget_risk, "confidence_level": confidence}, headers=HEADERS, timeout=10)
        if res.status_code == 200:
            data = res.json()
            c1, c2 = st.columns(2)
            with c1: st.markdown(f"<div class='kpi-card'><div class='kpi-title'>Value at Risk ({confidence*100}%)</div><div class='kpi-value' style='color:#FF5252;'>-{data['var_usd']} $</div></div>", unsafe_allow_html=True)
            with c2: st.markdown(f"<div class='kpi-card'><div class='kpi-title'>CVaR (Pire scénario)</div><div class='kpi-value' style='color:#FF5252;'>-{data['cvar_usd']} $</div></div>", unsafe_allow_html=True)
            st.info(f"💡 **Interprétation** : {data['interpretation']}")
        else:
            st.error(f"Erreur : {res.text}")

with tab5:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📅 Prochaines annonces")
        try:
            res_cal = requests.get(f"{API_URL}/calendar?limit=6", headers=HEADERS, timeout=5)
            if res_cal.status_code == 200:
                for ev in res_cal.json():
                    icon = "🔴" if str(ev.get('impact')).lower() in ["high", "3"] else "🟡"
                    st.markdown(f"{icon} **{ev.get('event', 'Evenement')}** <span style='color:#8B949E;'>({ev.get('date', '')[:10]})</span>", unsafe_allow_html=True)
        except: pass
    with col2:
        st.markdown("### 📰 Dernières actualités")
        try:
            res_news = requests.get(f"{API_URL}/news?limit=5", headers=HEADERS, timeout=5)
            if res_news.status_code == 200:
                for n in res_news.json():
                    st.markdown(f"- [{n['title']}]({n.get('link', '#')})")
        except: pass

with tab6:
    st.subheader("🔍 Explicabilité du modèle (SHAP) & Monitoring")
    st.markdown("""
    Le modèle **HAR-X** combine la volatilité réalisée passée (`RV_lag0`, `RV_lag5`, `RV_lag21`) et le **VIX**.  
    L'analyse SHAP quantifie la contribution de chaque variable à la prédiction.
    """)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Importance globale des variables")
        if Path("plots/shap_summary.png").exists():
            st.image("plots/shap_summary.png", use_container_width=True)
        else:
            st.warning("Graphique absent. Exécutez `python -m src.models.explain`.")
    with c2:
        st.markdown("#### Explication locale (une observation)")
        if Path("plots/shap_local.png").exists():
            st.image("plots/shap_local.png", use_container_width=True)
        else:
            st.warning("Graphique local absent.")

    st.markdown("#### Écart d'impact entre régimes (Haute vs Basse volatilité)")
    csv_path = Path("plots/shap_group_difference.csv")
    if not csv_path.exists():
        csv_path = Path("metrics/shap_group_difference.csv")
    if csv_path.exists():
        st.dataframe(pd.read_csv(csv_path), use_container_width=True)
        st.caption("Compare l'impact moyen absolu des variables entre les 100 jours les plus volatils et les 100 jours les plus calmes.")
    else:
        st.warning("Fichier `shap_group_difference.csv` absent.")

    st.markdown("---")
    st.markdown("### 🛡️ Monitoring de performance (60 derniers jours)")
    perf_path = Path("metrics/performance_report.json")
    if perf_path.exists():
        perf = json.loads(perf_path.read_text(encoding="utf-8"))
        m1, m2, m3 = st.columns(3)
        m1.metric("RMSE glissant 60j", f"{perf['rolling_rmse_60d']:.4f}")
        m2.metric("RMSE référence (holdout)", f"{perf['baseline_holdout_rmse']:.4f}")
        m3.metric("Seuil d'alerte", f"{perf['threshold_alert']:.4f}")
        if perf["alert_triggered"]:
            st.error(f"🚨 Alerte performance : action recommandée = {perf['recommended_action']}")
        else:
            st.success(f"✅ Modèle stable : {perf['recommended_action']}")
    else:
        st.info("Rapport de performance absent. Exécutez `python -m src.models.monitor_performance`.")
