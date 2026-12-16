from pathlib import Path
import re

p = Path("app/streamlit_app.py")
text = p.read_text(encoding="utf-8")

# 1) html() : supprime tous les retours a la ligne et indentations internes
old_html = '''def html(block: str):
    """Dedent et supprime les espaces initiaux pour eviter les blocs de code Markdown."""
    return textwrap.dedent(block).strip()'''

new_html = '''def html(block: str) -> str:
    """Nettoie un bloc HTML pour eviter tout rendu en bloc de code Markdown."""
    block = textwrap.dedent(block).strip()
    return re.sub(r"\\s+", " ", block)'''

if old_html in text:
    text = text.replace(old_html, new_html)
else:
    # fallback si la signature differe legerement
    text = re.sub(
        r"def html\(block: str\):.*?return textwrap\.dedent\(block\)\.strip\(\)",
        new_html,
        text,
        flags=re.S
    )

# 2) apply_dark_plotly() : supprime titlefont (invalide) et passe par update_xaxes/yaxes
old_plotly = '''def apply_dark_plotly(fig, height=380, title=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        font=dict(color="#E6EDF3", family="Inter"),
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=30 if title else 15, b=10),
        xaxis=dict(
            color="#8B949E", gridcolor="#30363D", linecolor="#30363D",
            tickfont=dict(color="#8B949E"), titlefont=dict(color="#8B949E")
        ),
        yaxis=dict(
            color="#8B949E", gridcolor="#30363D", linecolor="#30363D",
            tickfont=dict(color="#8B949E"), titlefont=dict(color="#8B949E")
        ),
        legend=dict(font=dict(color="#E6EDF3"), orientation="h", y=1.05),
    )
    return fig'''

new_plotly = '''def apply_dark_plotly(fig, height=380, title=None):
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
    return fig'''

if old_plotly in text:
    text = text.replace(old_plotly, new_plotly)
else:
    text = re.sub(
        r"def apply_dark_plotly\(fig, height=380, title=None\):.*?return fig",
        new_plotly,
        text,
        flags=re.S
    )

# 3) CSS additionnel : selectbox sombre + onglet actif bleu + dropdown popover
extra_css = '''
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
'''

if "Fix selectbox & popover contrast" not in text:
    text = text.replace("</style>", extra_css + "\n</style>")

# 4) S'assurer que 'import re' est present
if "import re" not in text.splitlines():
    text = "import re\n" + text

p.write_text(text, encoding="utf-8")
print("Patch UI applique avec succes.")
