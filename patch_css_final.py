from pathlib import Path

p = Path("app/streamlit_app.py")
text = p.read_text(encoding="utf-8")

extra_css = """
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
"""

if "Override variables natives Streamlit" not in text:
    text = text.replace("</style>", extra_css + "\n</style>")

# Nettoyer tout BOM residuel
text = text.replace("\ufeff", "")

p.write_text(text, encoding="utf-8")
print("CSS final applique et BOM nettoye.")
