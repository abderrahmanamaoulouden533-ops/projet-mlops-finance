import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Aide a la Decision Financiere", page_icon="📈", layout="wide")
import os`nAPI_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": "secret-key-etudiant-emsi"}

st.title("📈 Plateforme d'aide à la décision")
st.markdown("> ⚠️ **Avertissement :** Outil purement **éducatif**. Ne constitue pas un conseil en investissement.")

try:
    model_info = requests.get(f"{API_URL}/model-info", timeout=2).json()
    st.sidebar.success(f"API connectée. Version : {model_info['version']}")
except:
    st.sidebar.error("⚠️ API hors-ligne.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["📉 Prédiction de Volatilité", "💼 Allocation de Portefeuille", "📊 Analyse Technique"])

with tab1:
    st.sidebar.header("1. Marchés Mondiaux")
    gspc = st.sidebar.slider("S&P 500 (%)", -5.0, 5.0, 0.1, step=0.1)
    fchi = st.sidebar.slider("CAC 40 (%)", -5.0, 5.0, 0.0, step=0.1)
    gold = st.sidebar.slider("Or (%)", -5.0, 5.0, 0.0, step=0.1)
    eurusd = st.sidebar.slider("EUR/USD (%)", -5.0, 5.0, 0.0, step=0.1)
    usdjpy = st.sidebar.slider("USD/JPY (%)", -5.0, 5.0, 0.0, step=0.1)
    btc = st.sidebar.slider("Bitcoin (%)", -15.0, 15.0, 1.5, step=0.1)
    eth = st.sidebar.slider("Ethereum (%)", -15.0, 15.0, 1.5, step=0.1)
    oil = st.sidebar.slider("Pétrole (%)", -10.0, 10.0, -0.5, step=0.1)

    st.sidebar.header("2. Marché Marocain & Macro")
    masi = st.sidebar.slider("MASI (%)", -5.0, 5.0, 0.0, step=0.1)
    vix = st.sidebar.slider("VIX", 10.0, 80.0, 20.0, step=1.0)
    treasury = st.sidebar.slider("Taux US 10 ans (%)", 0.5, 5.5, 3.0, step=0.1)
    sentiment = st.sidebar.slider("Sentiment", -1.0, 1.0, 0.0, step=0.1)

    if st.button("Calculer la volatilité prévue", type="primary"):
        payload = {
            "gspc": gspc/100, "fchi": fchi/100, "gold": gold/100, "eurusd": eurusd/100,
            "usdjpy": usdjpy/100, "btc": btc/100, "eth": eth/100, "oil": oil/100,
            "masi": masi/100, "vix": vix, "treasury": treasury, "sentiment": sentiment
        }
        res = requests.post(f"{API_URL}/predict", json=payload, headers=HEADERS, timeout=5)
        if res.status_code == 200:
            pred = res.json()["predicted_volatility"]
            st.metric("Volatilité annualisée prévue", f"{pred*100:.2f} %")
        else:
            st.error(f"Erreur : {res.text}")

with tab2:
    st.subheader("Recommandation d'allocation")
    col1, col2 = st.columns(2)
    with col1: budget = st.number_input("Budget (USD)", min_value=1000, value=10000, step=1000)
    with col2: profile = st.selectbox("Profil", ["conservative", "moderate", "aggressive"], index=1)
        
    if st.button("Générer l'allocation", type="primary"):
        res = requests.post(f"{API_URL}/allocate", json={"budget": budget, "risk_profile": profile}, headers=HEADERS, timeout=5)
        if res.status_code == 200:
            data = res.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Rendement Attendu", f"{data['expected_annual_return']} %")
            c2.metric("Volatilité", f"{data['annual_volatility']} %")
            c3.metric("Sharpe", f"{data['sharpe_ratio']}")
            
            df_alloc = pd.DataFrame({
                "Actif": list(data["weights"].keys()),
                "Poids (%)": list(data["weights"].values()),
                "Montant (USD)": list(data["allocation_usd"].values())
            })
            st.dataframe(df_alloc, use_container_width=True)
            st.plotly_chart(px.pie(df_alloc, values='Montant (USD)', names='Actif'))
        else:
            st.error(f"Erreur : {res.text}")

with tab3:
    st.subheader("Graphique en Chandeliers Japonais (Candlestick)")
    st.markdown("Visualisez l'évolution des prix avec les moyennes mobiles (SMA 20 et SMA 50).")
    
    actifs = ["^GSPC", "^FCHI", "GC=F", "BTC-USD", "ETH-USD", "EURUSD=X", "USDJPY=X", "CL=F"]
    actif_choisi = st.selectbox("Choisissez un actif", actifs)
    
    try:
        df_raw = pd.read_csv("data/raw/market_prices_global.csv", header=[0, 1], index_col=0, parse_dates=True)
        
        # CORRECTION ICI : Extraction via xs() sur le niveau 1 (Tickers)
        df_actif = df_raw.xs(actif_choisi, axis=1, level=1).copy()
        
        # Calcul des moyennes mobiles
        df_actif['SMA_20'] = df_actif['Close'].rolling(window=20).mean()
        df_actif['SMA_50'] = df_actif['Close'].rolling(window=50).mean()
        
        # Creation du graphique
        fig = go.Figure(data=[go.Candlestick(
            x=df_actif.index,
            open=df_actif['Open'],
            high=df_actif['High'],
            low=df_actif['Low'],
            close=df_actif['Close'],
            name=actif_choisi
        )])
        
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif['SMA_20'], line=dict(color='orange', width=1.5), name='SMA 20'))
        fig.add_trace(go.Scatter(x=df_actif.index, y=df_actif['SMA_50'], line=dict(color='blue', width=1.5), name='SMA 50'))
        
        fig.update_layout(
            title=f"Historique de {actif_choisi}",
            yaxis_title="Prix",
            xaxis_title="Date",
            xaxis_rangeslider_visible=False,
            height=600
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Erreur lors du chargement du graphique : {e}")
