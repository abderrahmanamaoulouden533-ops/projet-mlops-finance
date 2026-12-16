from pathlib import Path
import re

p = Path("app/streamlit_app.py")
text = p.read_text(encoding="utf-8").replace("\ufeff", "")

# Supprimer les anciennes regles stAlert qui cassaient le contraste
text = re.sub(
    r"/\* Alertes / st\.info.*?\}\s*\}",
    "",
    text,
    flags=re.S,
)

new_alert_css = """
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
"""

if "Alertes : fond sombre" not in text:
    text = text.replace("</style>", new_alert_css + "\n</style>")

p.write_text(text, encoding="utf-8")
print("CSS alertes corrige (contraste garanti) et BOM nettoye.")
