"""Home page of Echpochmak AI, a draft-analytics concept for the Uzbekistan Esport Championship.

Run with:  streamlit run Home.py
"""
import base64

import streamlit as st

from app_utils import ROOT, clean_data, load_csv, load_heroes, load_matches, page_setup
from theme import (ANGLE_COLORS, BLUE, GOLD, LIME, LINE, MUTED, PANEL, TAGLINE, TEXT, footer, section)

page_setup("Home")

logo_b64 = base64.b64encode((ROOT / "assets" / "echpochmak_logo_512.png").read_bytes()).decode()
st.markdown(f"""
<div style="display:grid;grid-template-columns:230px 1fr;gap:34px;align-items:center;margin-bottom:8px">
  <img src="data:image/png;base64,{logo_b64}" style="width:230px;filter:drop-shadow(0 0 28px rgba(242,180,75,.25))">
  <div>
    <div class="kicker">Uzbekistan Esport Championship &middot; Dota 2 &middot; concept</div>
    <div style="font:800 4.2rem 'Barlow Condensed',sans-serif;letter-spacing:.03em;text-transform:uppercase;
                color:{TEXT};line-height:.95">Echpochmak AI</div>
    <div style="font:700 1.35rem 'Barlow Condensed',sans-serif;letter-spacing:.16em;text-transform:uppercase;
                color:{GOLD};margin:8px 0 10px">{TAGLINE}</div>
    <div class="page-sub">Live draft analytics for the championship broadcast. While the captains ban and pick on
    stage, a machine-learning model trained on ranked matches from Crusader to Divine reads every draft from three angles and
    shows the audience which team the draft favours, which hero the team on the clock should take, and the
    projected win probability once the draft is locked.</div>
  </div>
</div>""", unsafe_allow_html=True)

matches, heroes = load_matches(), load_heroes()
test = load_csv("metrics_test.csv", index_col=0)
final = test.loc["Logistic Regression"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Ranked matches used", f"{len(clean_data()[0]):,}", f"of {len(matches):,} downloaded", delta_color="off")
c2.metric("Heroes modelled", len(heroes))
c3.metric("Hero pairs scored", f"{len(heroes) * (len(heroes) - 1):,}")
c4.metric("Test accuracy", f"{final['accuracy']:.1%}",
          f"{final['accuracy'] - test.loc['Baseline: majority class', 'accuracy']:+.1%} vs majority guess")
c5.metric("Test ROC-AUC", f"{final['roc_auc']:.3f}",
          f"{final['roc_auc'] - test.loc['Baseline: stronger heroes', 'roc_auc']:+.3f} vs simple rule")

section("The three angles")
angles = [
    ("01", "Meta", "What each picked hero brings on its own in the current patch.",
     "Each hero's smoothed win rate, plus what its role and base stats add, learned from the training matches.",
     "Abaddon wins 55 % of his games this patch; Nature's Prophet only 41 %."),
    ("02", "Counterpicks", "How well our heroes beat their specific heroes.",
     "For every hero pair across the two teams, the extra win rate beyond what the two heroes' own strength predicts.",
     "Mars beats Pudge by an extra 5.2 points."),
    ("03", "Synergy", "How well pairs of heroes on the same team work together.",
     "For every hero pair on one team, the extra win rate beyond what their individual strength predicts.",
     "Spectre with Abaddon: +1.1 points."),
]
cols = st.columns(3)
for col, (num, name, question, how, example) in zip(cols, angles):
    color = ANGLE_COLORS[name]
    col.markdown(f"""
<div class="panel" style="height:100%;border-top:3px solid {color}">
  <div style="display:flex;justify-content:space-between;align-items:baseline">
    <div style="font:800 1.7rem 'Barlow Condensed',sans-serif;letter-spacing:.08em;text-transform:uppercase;color:{color}">{name}</div>
    <div style="font:800 2rem 'Barlow Condensed',sans-serif;color:#2b3442">{num}</div>
  </div>
  <div style="color:{TEXT};font-weight:600;margin:4px 0 6px">{question}</div>
  <div style="color:{MUTED};font-size:.88rem">{how}</div>
  <div style="color:{MUTED};font-size:.85rem;margin-top:8px;border-left:2px solid {LINE};padding-left:8px">{example}</div>
</div>""", unsafe_allow_html=True)
st.markdown(f"<div class='muted' style='font-size:.85rem;margin-top:8px'>The angles are not a separate model: they "
            "are the final Logistic Regression's own contributions, grouped. Added together they give the model's "
            "estimate, so every number on screen can be traced back to the model.</div>", unsafe_allow_html=True)

section("On the broadcast")
cols = st.columns(3)
blocks = [
    ("During bans", "For the team on the clock, the screen lists the opponent's strongest remaining heroes: "
     "the picks worth denying."),
    ("During picks", "Every available hero is scored by the win chance it would give the picking team. The top "
     "three are shown with their Meta, Counterpick and Synergy values."),
    ("Draft locked", "Both teams' projected win probability and a triangle showing which angle each team won."),
]
for col, (title, text) in zip(cols, blocks):
    col.markdown(f"""
<div class="panel" style="height:100%;border-left:3px solid {BLUE}">
  <div style="font:800 1.3rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;text-transform:uppercase;color:{TEXT}">{title}</div>
  <div style="color:{MUTED};font-size:.92rem;margin-top:4px">{text}</div>
</div>""", unsafe_allow_html=True)

section("Pipeline")
st.graphviz_chart(f"""
digraph {{
    bgcolor="transparent"; rankdir=LR; pad=0.2;
    node [shape=box, style="filled", fillcolor="{PANEL}", color="{LINE}", fontcolor="{TEXT}",
          fontname="Helvetica", fontsize=11, margin="0.25,0.12"];
    edge [color="{MUTED}", arrowsize=0.7];
    api [label="OpenDota API\\n150k ranked matches\\n127 heroes"];
    clean [label="Cleaning\\nabandoned games,\\ninvalid drafts"];
    split [label="Split\\n70 / 15 / 15"];
    feat [label="Three angles\\nMeta, Counterpicks,\\nSynergy features"];
    models [label="3 models + tuning\\nLogReg, RF, LightGBM"];
    eval [label="Test evaluation\\nmodel choice"];
    desk [label="Draft Desk\\nlive broadcast", color="{GOLD}", fontcolor="{GOLD}"];
    api -> clean -> split -> feat -> models -> eval -> desk;
}}""", width="stretch")

section("Sections")
pages = [
    ("Draft Desk", "Broadcast screen for a live Captains Mode draft: advantage bar, three angles, recommendations, final projection."),
    ("Pick Assistant", "Step-by-step tool for players: enter rank, side and picks, get the best next hero."),
    ("Data Explorer", "Dashboard of the clean matches: distributions, hero statistics, matchups, correlations."),
    ("Preprocessing", "Cleaning, smoothing, feature engineering, scaling and the train / validation / test split."),
    ("Model Training", "Train Logistic Regression, Random Forest or LightGBM with your own hyperparameters."),
    ("Evaluation", "Test-set metrics, ROC and calibration curves, confusion matrix, results by rank."),
]
rows = "".join(
    f"<tr><td style='padding:9px 14px;font:700 1.05rem Barlow Condensed,sans-serif;letter-spacing:.08em;"
    f"text-transform:uppercase;color:{TEXT};white-space:nowrap;border-bottom:1px solid {LINE}'>{n}</td>"
    f"<td style='padding:9px 14px;color:{MUTED};border-bottom:1px solid {LINE}'>{d}</td></tr>" for n, d in pages)
st.markdown(f"<table style='width:100%;border-collapse:collapse;background:{PANEL};border:1px solid {LINE}'>{rows}</table>",
            unsafe_allow_html=True)

section("What the numbers mean")
st.markdown(
    f"<div class='panel muted'>The draft gives a real but limited edge. From the draft alone the model picks the "
    f"winner about <b style='color:{TEXT}'>{final['accuracy']:.0%}</b> of the time on matches it has never seen; "
    "the rest is decided by the players. On the broadcast, the numbers describe how favourable each draft is, "
    "not who will certainly win. The model was trained on public ranked matches from a single patch; a production "
    "version for the championship would be retrained on professional games after every patch, starting with "
    "the Meta angle.</div>", unsafe_allow_html=True)
footer()
