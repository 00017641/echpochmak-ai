"""Visual identity for the app: arena-dark broadcast style.

Palette taken from the championship's stage look: near-black arena, electric-blue
spotlights, a lime accent tag and ember-red stage fire, plus the gold of the
Echpochmak AI logo. No organiser logos are used.
"""
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG = "#07090C"
PANEL = "#10151C"
PANEL_2 = "#161C25"
LINE = "#232B36"
TEXT = "#E8ECF1"
MUTED = "#8A94A6"
LIME = "#9BE22D"
BLUE = "#2F7BFF"
EMBER = "#FF4A2B"
GOLD = "#F2B44B"          # from the Echpochmak logo
TEAL = "#2EC4B6"
RADIANT, DIRE = LIME, EMBER

BRAND = "Echpochmak AI"
TAGLINE = "Meta. Counterpicks. Synergy. Three angles of the draft."
ANGLE_COLORS = {"Meta": GOLD, "Counterpicks": BLUE, "Synergy": TEAL}
ANGLE_HELP = {
    "Meta": "What each picked hero brings on its own in the current patch: strength, role and stats",
    "Counterpicks": "How well a team's heroes beat the other team's specific heroes",
    "Synergy": "How well pairs of heroes on the same team work together",
}

DISCLAIMER = ("Echpochmak AI is an independent student concept prepared for the Uzbekistan Esport Championship. "
              "Not affiliated with or endorsed by the organisers. Match data: OpenDota. "
              "Dota 2 is a trademark of Valve Corporation.")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"], .stMarkdown, p, li, label {{
    font-family: 'Inter', system-ui, sans-serif;
}}
[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(1200px 420px at 50% -120px, rgba(47,123,255,0.22), transparent 70%),
        radial-gradient(600px 300px at 90% -80px, rgba(155,226,45,0.07), transparent 70%),
        {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #0B0F14; border-right: 1px solid {LINE}; }}
[data-testid="stSidebarNav"] a span {{
    font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase;
    letter-spacing: .08em; font-weight: 600; font-size: 1.02rem;
}}
h1, h2, h3, h4, h5 {{
    font-family: 'Barlow Condensed', sans-serif !important; text-transform: uppercase;
    letter-spacing: .04em; font-weight: 700 !important;
}}
h1 {{ font-size: 3rem !important; line-height: 1.0 !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}

/* buttons: sharp, condensed, uppercase */
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{
    border-radius: 2px; font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase;
    letter-spacing: .1em; font-weight: 700; border: 1px solid {LINE};
}}
.stButton button[kind="primary"] {{ background: {LIME}; color: #0A0D10; border-color: {LIME}; }}
.stButton button[kind="primary"]:hover {{ background: #b4f04f; color: #0A0D10; }}

/* tabs */
[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
[data-baseweb="tab"] {{
    font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase; letter-spacing: .1em;
    font-weight: 600; font-size: 1.05rem; padding: 8px 18px; border-radius: 0;
}}
[data-baseweb="tab-highlight"] {{ background: {LIME}; }}

/* metrics as broadcast stat tiles */
[data-testid="stMetric"] {{
    background: {PANEL}; border: 1px solid {LINE}; border-left: 3px solid {BLUE};
    padding: 14px 16px 10px; border-radius: 0;
}}
[data-testid="stMetricLabel"] p {{
    font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase;
    letter-spacing: .12em; color: {MUTED}; font-size: .9rem;
}}
[data-testid="stMetricValue"] {{
    font-family: 'Barlow Condensed', sans-serif; font-weight: 700; font-variant-numeric: tabular-nums;
}}
[data-testid="stExpander"] details {{ border-radius: 0; border: 1px solid {LINE}; background: {PANEL}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; }}
div[data-baseweb="select"] > div, .stTextInput input {{ border-radius: 2px; }}
hr {{ border-color: {LINE}; }}
[data-testid="stSidebarHeader"] {{ height: auto; padding-top: 18px; }}
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] {{ height: 92px !important; width: auto; max-width: 100%; }}

/* custom components */
.kicker {{
    display: inline-block; background: {LIME}; color: #0A0D10; font-family: 'Barlow Condensed', sans-serif;
    font-weight: 800; letter-spacing: .14em; text-transform: uppercase; font-size: .85rem;
    padding: 3px 16px; clip-path: polygon(8px 0, 100% 0, calc(100% - 8px) 100%, 0 100%); margin-bottom: 10px;
}}
.page-sub {{ color: {MUTED}; max-width: 900px; font-size: 1.02rem; margin-top: -6px; }}
.section {{
    font-family: 'Barlow Condensed', sans-serif; text-transform: uppercase; letter-spacing: .14em;
    font-weight: 700; color: {TEXT}; font-size: 1.15rem; border-left: 3px solid {LIME};
    padding-left: 10px; margin: 26px 0 10px;
}}
.panel {{ background: {PANEL}; border: 1px solid {LINE}; padding: 16px 18px; }}
.muted {{ color: {MUTED}; }}
.footer {{
    margin-top: 48px; padding-top: 14px; border-top: 1px solid {LINE}; color: #5d6676; font-size: .78rem;
}}
</style>
"""


def _plotly_template():
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL,
        font=dict(family="Inter, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(family="Barlow Condensed, sans-serif", size=20, color=TEXT), x=0.01),
        colorway=[BLUE, LIME, EMBER, "#F5B83D", "#A76BFF", "#2EC4B6", "#E8ECF1"],
        xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
        yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        hoverlabel=dict(bgcolor=PANEL_2, font_family="Inter"),
    )
    return t


pio.templates["arena"] = _plotly_template()
pio.templates.default = "plotly_dark+arena"


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(kicker, title, subtitle=None):
    st.markdown(f"<div class='kicker'>{html.escape(kicker)}</div>", unsafe_allow_html=True)
    st.markdown(f"# {title}")
    if subtitle:
        st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)


def section(title):
    st.markdown(f"<div class='section'>{html.escape(title)}</div>", unsafe_allow_html=True)


def footer():
    st.markdown(f"<div class='footer'>{html.escape(DISCLAIMER)}</div>", unsafe_allow_html=True)


def angle_chips(points, compact=False):
    """Three coloured chips, e.g. META +1.2 | COUNTER +3.4 | SYNERGY +0.8 (win-rate points)."""
    short = {"Meta": "META", "Counterpicks": "COUNTER", "Synergy": "SYNERGY"}
    chips = []
    for angle, color in ANGLE_COLORS.items():
        v = float(points[angle])
        chips.append(
            f"<span style='display:inline-block;border:1px solid {color}55;border-left:3px solid {color};"
            f"padding:1px 7px;margin:2px 4px 2px 0;font:700 {'.72' if compact else '.8'}rem Barlow Condensed,sans-serif;"
            f"letter-spacing:.1em;color:{TEXT}'>{short[angle]} "
            f"<span style='color:{LIME if v >= 0 else EMBER}'>{v:+.1f}</span></span>")
    return "".join(chips)


def triangle_chart(points_a, points_b, name_a, name_b, color_a, color_b, height=340, title="THREE ANGLES"):
    """Overlaid triangles on the Meta / Counterpicks / Synergy axes.

    Each axis shows 50 + the team's angle points, so 50 is neutral and the team whose
    corner reaches further out wins that angle."""
    axes = list(ANGLE_COLORS)
    a = [50 + float(points_a[k]) for k in axes]
    b = [50 + float(points_b[k]) for k in axes]
    span = max(6.0, max(abs(v - 50) for v in a + b) + 2)
    fig = go.Figure()
    for vals, name, color in ((a, name_a, color_a), (b, name_b, color_b)):
        fig.add_trace(go.Scatterpolar(
            r=vals + vals[:1], theta=[x.upper() for x in axes] + [axes[0].upper()], name=name,
            fill="toself", fillcolor=_rgba(color, 0.18), line=dict(color=color, width=3),
            marker=dict(size=7), hovertemplate="%{theta}: %{r:.1f}<extra>" + name + "</extra>"))
    fig.update_layout(
        title=title, height=height, showlegend=True,
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
        polar=dict(bgcolor=PANEL,
                   radialaxis=dict(range=[50 - span, 50 + span], showticklabels=False, gridcolor=LINE, linecolor=LINE),
                   angularaxis=dict(gridcolor=LINE, linecolor=LINE, rotation=90, direction="clockwise",
                                    tickfont=dict(family="Barlow Condensed, sans-serif", size=15, color=TEXT))),
        margin=dict(l=85, r=85, t=50, b=30))
    return fig


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"
