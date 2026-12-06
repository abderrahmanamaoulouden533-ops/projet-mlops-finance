import os
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Aide a la Decision Financiere", page_icon="📈", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": os.getenv("APP_API_KEY", "secret-key-etudiant-emsi")}

st.title("📈 Plateforme d'aide à la décision")
st.markdown("> ⚠️ **Avertissement :** Outil purement **éducatif**. Ne constitue pas un conseil en investissement.")

# --- Info API + version modèle ---
try:
    model_info = requests.get(f"{API_URL}/model-info", timeout=2).json()
    schema = model_info.get("feature_schema", {})
    st.sidebar.success(f"API connectée. Modèle : {model_info['model_name']}")
    if schema:
        st.sidebar.caption(
            f"Version : {schema.get('model_type','?')} | RMSE holdout : {schema.get('holdout_rmse','?')}"
        )
except Exception:
    st.sidebar.error("⚠️ API hors-ligne.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📉 Prédiction de Volatilité", 
    "💼 Allocation de Portefeuille", 
    "📊 Analyse Technique", 
    "📰 Actualités & Macro",
    "🤖 Assistant IA"
])
with tab1:
    st.subheader("Prédiction de volatilité réalisée S&P 500 à J+1")
    st.caption(
        "Le modèle HAR-X (HAR + VIX) estime la volatilité réalisée annualisée sur 21 jours. "
        "Les composantes HAR (RV sur 1j, 5j, 21j) sont calculées automatiquement depuis les dernières données."
    )

    vix = st.slider("Niveau du VIX", 8.0, 80.0, 20.0, step=0.5)

    with st.expander("🔧 Scénario expert : override de la volatilité réalisée (RV_lag0)"):
        override = st.checkbox("Overrider RV_lag0 (what-if)")
        rv_override = st.slider(
            "RV_lag0 (vol annualisée, décimal)",
            0.03, 1.0, 0.15, step=0.01, disabled=not override,
        )

    if st.button("Calculer la volatilité prévue", type="primary"):
        payload = {"vix": vix}
        if override:
            payload["rv_lag0"] = rv_override
        try:
            res = requests.post(f"{API_URL}/predict", json=payload, headers=HEADERS, timeout=5)
        except Exception as e:
            st.error(f"Erreur réseau : {e}")
            res = None
        if res is not None:
            if res.status_code == 200:
                body = res.json()
                c1, c2 = st.columns(2)
                c1.metric("Volatilité annualisée prévue", f"{body['predicted_volatility_pct']:.2f} %")
                c2.metric("Source RV_lag0", body["rv_lag0_source"])
                st.json(body["inputs_used"])
            else:
                st.error(f"Erreur API ({res.status_code}) : {res.text}")

with tab2:
    st.subheader("Recommandation d'allocation")
    col1, col2 = st.columns(2)
    with col1:
        budget = st.number_input("Budget (USD)", min_value=1000, value=10000, step=1000)
    with col2:
        profile = st.selectbox("Profil", ["conservative", "moderate", "aggressive"], index=1)

    if st.button("Générer l'allocation", type="primary"):
        res = requests.post(
            f"{API_URL}/allocate",
            json={"budget": budget, "risk_profile": profile},
            headers=HEADERS, timeout=5,
        )
        if res.status_code == 200:
            data = res.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Rendement Attendu", f"{data['expected_annual_return']} %")
            c2.metric("Volatilité", f"{data['annual_volatility']} %")
            c3.metric("Sharpe", f"{data['sharpe_ratio']}")

            df_alloc = pd.DataFrame({
                "Actif": list(data["weights"].keys()),
                "Poids (%)": list(data["weights"].values()),
                "Montant (USD)": list(data["allocation_usd"].values()),
            })
            st.dataframe(df_alloc, width='stretch')
            st.plotly_chart(px.pie(df_alloc, values="Montant (USD)", names="Actif"))
        else:
            st.error(f"Erreur : {res.text}")

with tab3:
    st.subheader("Graphique en Chandeliers Japonais (Candlestick)")
    st.markdown("Visualisez l'évolution des prix avec les moyennes mobiles (SMA 20 et SMA 50).")

    actifs = ["^GSPC", "^FCHI", "GC=F", "BTC-USD", "ETH-USD", "EURUSD=X", "USDJPY=X", "CL=F"]
    actif_choisi = st.selectbox("Choisissez un actif", actifs)

    try:
        df_raw = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        df_actif = df_raw.xs(actif_choisi, axis=1, level=1).copy()
        df_actif["SMA_20"] = df_actif["Close"].rolling(window=20).mean()
        df_actif["SMA_50"] = df_actif["Close"].rolling(window=50).mean()

        fig = go.Figure(data=[go.Candlestick(
            x=df_actif.index,
            open=df_actif["Open"], high=df_actif["High"],
            low=df_actif["Low"], close=df_actif["Close"],
            name=actif_choisi,
        )])
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["SMA_20"],
                                 line=dict(color="orange", width=1.5), name="SMA 20"))
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif["SMA_50"],
                                 line=dict(color="blue", width=1.5), name="SMA 50"))
        fig.update_layout(
            title=f"Historique de {actif_choisi}",
            yaxis_title="Prix", xaxis_title="Date",
            xaxis_rangeslider_visible=False, height=600,
        )
        st.plotly_chart(fig, width='stretch')
    except Exception as e:
        st.error(f"Erreur lors du chargement du graphique : {e}")

with tab4:
    st.subheader("📅 Prochains Événements Macroéconomiques")
    st.markdown("Les annonces majeures (Fed, Inflation, Emploi) peuvent impacter la volatilité.")
    try:
        # Timeout augmenté à 10s pour éviter les faux négatifs
        cal = requests.get(f"{API_URL}/calendar", timeout=10).json()
        if cal:
            for ev in cal:
                st.info(f"**{ev['date'][:10]}** - {ev['event']} ({ev['impact']}) : {ev['description']}")
        else:
            st.write("Aucun événement à venir dans le calendrier.")
    except Exception as e:
        st.warning(f"Impossible de charger le calendrier économique. Erreur : {e}")

    st.divider()

    st.subheader("📰 Dernières Actualités Financières")
    try:
        # Timeout augmenté à 10s car la requête vers CNBC peut être lente
        news = requests.get(f"{API_URL}/news", timeout=10).json()
        if news:
            for n in news:
                st.markdown(f"**[{n['title']}]({n['link']})** \n*{n['source']} - {n['published']}*")
        else:
            st.write("Aucune actualité disponible.")
    except Exception as e:
        st.warning(f"Impossible de charger les actualités. Erreur : {e}") 
with tab5:
    st.subheader("🤖 Assistant Financier Intelligent")
    st.caption("Posez des questions sur la volatilité prévue ou les actualités du jour.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Afficher l'historique du chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Boîte de saisie
    if prompt := st.chat_input("Ex: Quelle est la volatilité prévue aujourd'hui ?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyse des données en cours..."):
                try:
                    res = requests.post(
                        f"{API_URL}/chat",
                        json={"message": prompt},
                        headers={"X-API-Key": os.getenv("APP_API_KEY", "secret-key-etudiant-emsi")},
                        timeout=90
                    )
                    if res.status_code == 200:
                        response = res.json()["response"]
                        st.markdown(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    else:
                        st.error(f"Erreur API : {res.text}")
                except Exception as e:
                    st.error(f"Erreur de connexion : {e}")       