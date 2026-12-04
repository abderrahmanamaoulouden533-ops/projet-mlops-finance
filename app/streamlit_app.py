import streamlit as st
import requests
import pandas as pd

# Configuration de la page
st.set_page_config(page_title="Aide a la Decision Financiere", page_icon="📈", layout="wide")

API_URL = "http://127.0.0.1:8000"

st.title("📈 Plateforme d'aide à la décision en risque de marché")
st.markdown("""
> ⚠️ **Avertissement :** Cet outil est purement **éducatif**. Il ne constitue en aucun cas un conseil en investissement. 
> Les marchés financiers sont risqués et les performances passées ne préjugent pas des performances futures.
""")

# Verification de l'etat de l'API et affichage de la version
try:
    health = requests.get(f"{API_URL}/health", timeout=2).json()
    model_info = requests.get(f"{API_URL}/model-info", timeout=2).json()
    st.sidebar.success(f"API connectée. Modèle : {model_info['model_name']} (alias: {model_info['alias']})")
except requests.exceptions.RequestException:
    st.sidebar.error("⚠️ API hors-ligne. Veuillez démarrer le conteneur Docker.")
    st.stop()

st.sidebar.header("Paramètres d'entrée")
st.sidebar.markdown("Simulez les rendements quotidiens des actifs (en %) :")

# Sliders pour les rendements (en pourcentage pour l'utilisateur)
gspc = st.sidebar.slider("S&P 500", -5.0, 5.0, 0.1, step=0.1)
gold = st.sidebar.slider("Or", -5.0, 5.0, 0.0, step=0.1)
eurusd = st.sidebar.slider("EUR/USD", -5.0, 5.0, 0.0, step=0.1)
btc = st.sidebar.slider("Bitcoin", -15.0, 15.0, 1.5, step=0.1)
oil = st.sidebar.slider("Pétrole (WTI)", -10.0, 10.0, -0.5, step=0.1)

if st.button("Calculer la volatilité prévue", type="primary"):
    payload = {
        "gspc": gspc / 100.0,
        "gold": gold / 100.0,
        "eurusd": eurusd / 100.0,
        "btc": btc / 100.0,
        "oil": oil / 100.0
    }
    
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        if response.status_code == 200:
            pred = response.json()["predicted_volatility"]
            
            st.subheader("Résultat de la prévision")
            col1, col2 = st.columns(2)
            col1.metric(label="Volatilité annualisée prévue (S&P 500)", value=f"{pred*100:.2f} %")
            
            if pred > 0.20:
                col2.error("Risque ÉLEVÉ : La volatilité prévue est supérieure à 20%.")
            elif pred > 0.12:
                col2.warning("Risque MODÉRÉ : La volatilité prévue se situe entre 12% et 20%.")
            else:
                col2.success("Risque FAIBLE : La volatilité prévue est inférieure à 12%.")
        else:
            st.error(f"Erreur de l'API : {response.json().get('detail')}")
    except Exception as e:
        st.error(f"Erreur de communication avec l'API : {e}")
