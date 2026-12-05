"""Draft Desk: live broadcast display for a tournament draft.

The operator enters each ban and pick as it happens on stage. After every action the model
re-estimates both teams' win chances, the board shows the advantage, and the team on the clock
gets the model's recommended picks (or suggested bans). When the draft is complete, the screen
shows the final projected win probability.
"""
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import BRACKETS, MODEL_BRACKETS, load_heroes, load_model, page_setup
from angles import ANGLES, candidate_angles, team_angles
from draft_assistant import predict_draft, recommend_picks
from theme import (ANGLE_COLORS, ANGLE_HELP, BLUE, DIRE, GOLD, LINE, LIME, MUTED, PANEL, PANEL_2, RADIANT, TEXT,
                   angle_chips, footer, triangle_chart)

page_setup("Draft Desk")
model, featurizer = load_model()
heroes = load_heroes()
NAME = dict(zip(heroes["id"], heroes["localized_name"]))
IMG = dict(zip(heroes["id"], heroes["img_url"]))
ALL_IDS = list(heroes["id"])

# Simplified Captains Mode order: A = first-pick team. 14 bans and 10 picks (5 per team).
SEQUENCE = ([("A", "ban"), ("B", "ban"), ("A", "ban"), ("B", "ban")]
            + [("A", "pick"), ("B", "pick"), ("B", "pick"), ("A", "pick")]
            + [("A", "ban"), ("B", "ban")] * 3
            + [("B", "pick"), ("A", "pick"), ("A", "pick"), ("B", "pick")]
            + [("A", "ban"), ("B", "ban")] * 2
            + [("A", "pick"), ("B", "pick")])

S = st.session_state
S.setdefault("desk_actions", [])
S.setdefault("desk_cfg", {"A": "TASHKENT", "B": "BUKHARA", "a_side": "Radiant",
                          "stage": "GRAND FINAL", "game": 1, "rank": 75})
cfg = S.desk_cfg
actions = S.desk_actions

# ---------------------------------------------------------------- setup controls
with st.sidebar:
    st.markdown("### Match setup")
    cfg["A"] = st.text_input("First-pick team", cfg["A"]).upper()[:16]
    cfg["B"] = st.text_input("Second-pick team", cfg["B"]).upper()[:16]
    cfg["a_side"] = st.radio(f"{cfg['A']} plays on", ["Radiant", "Dire"],
                             index=["Radiant", "Dire"].index(cfg["a_side"]), horizontal=True)
    cfg["stage"] = st.selectbox("Stage", ["GROUP STAGE", "QUARTER-FINAL", "SEMI-FINAL", "GRAND FINAL"],
                                index=["GROUP STAGE", "QUARTER-FINAL", "SEMI-FINAL", "GRAND FINAL"].index(cfg["stage"]))
    cfg["game"] = st.number_input("Game", 1, 5, cfg["game"])
    medal = st.select_slider("Skill level for the model", MODEL_BRACKETS,
                             value=BRACKETS[min(cfg["rank"] // 10, 7)])
    cfg["rank"] = [k for k, v in BRACKETS.items() if v == medal][0] * 10 + 5

side_of = {"A": cfg["a_side"].lower(), "B": "dire" if cfg["a_side"] == "Radiant" else "radiant"}

# Example draft for demonstrations: fixed heroes, so the demo is the same every time.
# Order follows SEQUENCE (bans and picks alternate as in Captains Mode).
EXAMPLE = ["Morphling", "Medusa", "Riki", "Meepo",                     # bans
           "Pudge", "Spectre", "Lion", "Sniper",                       # picks
           "Necrophos", "Weaver", "Troll Warlord", "Abaddon", "Wraith King", "Omniknight",   # bans
           "Mars", "Crystal Maiden", "Faceless Void", "Earthshaker",    # picks
           "Invoker", "Juggernaut", "Phantom Assassin", "Sven",         # bans
           "Lina", "Windranger"]                                        # picks
BY_NAME = {v: k for k, v in NAME.items()}
with st.sidebar:
    st.markdown("### Demo")
    demo_steps = st.select_slider("Example draft up to", ["Ban phase 1", "Picks 1-4", "Picks 5-8", "Complete"],
                                  value="Complete")
    if st.button("Load example draft", width="stretch"):
        n = {"Ban phase 1": 4, "Picks 1-4": 8, "Picks 5-8": 18, "Complete": 24}[demo_steps]
        S.desk_actions[:] = [BY_NAME[h] for h in EXAMPLE[:n]]
        st.rerun()
demo_q = st.query_params.get("demo")
if demo_q and not S.get("demo_loaded"):
    S.desk_actions[:] = [BY_NAME[h] for h in EXAMPLE[:{"mid": 14, "final": 24}.get(demo_q, 0)]]
    S.demo_loaded = True

color_of = {t: RADIANT if side_of[t] == "radiant" else DIRE for t in "AB"}


# ---------------------------------------------------------------- draft state
def state_after(n):
    """Picks and bans after the first n actions."""
    picks, bans = {"A": [], "B": []}, {"A": [], "B": []}
    for (team, kind), hero in zip(SEQUENCE[:n], actions[:n]):
        (picks if kind == "pick" else bans)[team].append(hero)
    return picks, bans


def prob_a(picks):
    """Model probability that team A wins, given the picks so far."""
    radiant = picks["A"] if side_of["A"] == "radiant" else picks["B"]
    dire = picks["B"] if side_of["A"] == "radiant" else picks["A"]
    p = predict_draft(model, featurizer, radiant, dire, cfg["rank"])
    return p if side_of["A"] == "radiant" else 1 - p


picks, bans = state_after(len(actions))
done = len(actions) >= len(SEQUENCE)
p_a = prob_a(picks)
next_team, next_kind = (None, None) if done else SEQUENCE[len(actions)]
taken = set(actions)
available = [h for h in ALL_IDS if h not in taken]

# ---------------------------------------------------------------- top controls row
head_l, head_r = st.columns([4, 1])
with head_l:
    st.markdown("<div class='kicker'>Echpochmak AI &middot; Uzbekistan Esport Championship &middot; concept</div>",
                unsafe_allow_html=True)
with head_r:
    broadcast = st.toggle("Broadcast view", value=False, help="Hide the operator controls for the stage screen")
if broadcast:
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stHeader']{display:none}</style>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------- HTML building blocks
def esc(s):
    return html.escape(str(s))


def scorebar():
    phase = "DRAFT COMPLETE" if done else f"{esc(cfg[next_team])} &middot; {next_kind.upper()} {len(actions) + 1}/24"
    a_c, b_c = color_of["A"], color_of["B"]
    return f"""
<div style="display:grid;grid-template-columns:1fr auto 1fr;align-items:stretch;border:1px solid {LINE};
            background:{PANEL};margin-bottom:10px">
  <div style="padding:14px 22px;border-left:6px solid {a_c};display:flex;flex-direction:column;justify-content:center">
    <div style="font:800 2.4rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;color:{TEXT};line-height:1">{esc(cfg['A'])}</div>
    <div style="font:600 .85rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{a_c}">{side_of['A'].upper()}</div>
  </div>
  <div style="padding:10px 34px;background:{PANEL_2};text-align:center;border-left:1px solid {LINE};border-right:1px solid {LINE}">
    <div style="font:700 .8rem 'Barlow Condensed',sans-serif;letter-spacing:.24em;color:{MUTED}">{esc(cfg['stage'])} &middot; GAME {int(cfg['game'])}</div>
    <div style="font:800 1.9rem 'Barlow Condensed',sans-serif;letter-spacing:.08em;color:{TEXT}">CAPTAINS DRAFT</div>
    <div style="font:700 .9rem 'Barlow Condensed',sans-serif;letter-spacing:.16em;color:{LIME}">{phase}</div>
  </div>
  <div style="padding:14px 22px;border-right:6px solid {b_c};text-align:right;display:flex;flex-direction:column;justify-content:center">
    <div style="font:800 2.4rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;color:{TEXT};line-height:1">{esc(cfg['B'])}</div>
    <div style="font:600 .85rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{b_c}">{side_of['B'].upper()}</div>
  </div>
</div>"""


def advantage_bar(p):
    a, b = p * 100, (1 - p) * 100
    lead = cfg["A"] if p > 0.5 else cfg["B"]
    label = "EVEN DRAFT" if abs(p - 0.5) < 0.01 else f"DRAFT EDGE: {esc(lead)}"
    return f"""
<div style="margin:4px 0 16px">
  <div style="display:flex;justify-content:space-between;font:700 .8rem 'Barlow Condensed',sans-serif;
              letter-spacing:.2em;color:{MUTED};margin-bottom:4px">
    <span>WIN PROBABILITY</span><span style="color:{TEXT}">{label}</span><span>MODEL: LOGISTIC REGRESSION</span>
  </div>
  <div style="display:flex;height:46px;border:1px solid {LINE};background:{PANEL};position:relative">
    <div style="width:{a:.2f}%;background:linear-gradient(90deg,{color_of['A']}33,{color_of['A']});display:flex;
                align-items:center;padding-left:14px;font:800 1.7rem 'Barlow Condensed',sans-serif;color:#0A0D10;
                transition:width .6s">{a:.1f}%</div>
    <div style="width:{b:.2f}%;background:linear-gradient(90deg,{color_of['B']},{color_of['B']}33);display:flex;
                align-items:center;justify-content:flex-end;padding-right:14px;
                font:800 1.7rem 'Barlow Condensed',sans-serif;color:#0A0D10;transition:width .6s">{b:.1f}%</div>
    <div style="position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:{TEXT};opacity:.7"></div>
  </div>
</div>"""


def team_panel(team):
    c = color_of[team]
    slots = []
    on_clock_pick = (not done) and next_team == team and next_kind == "pick"
    for i in range(5):
        if i < len(picks[team]):
            h = picks[team][i]
            slots.append(f"""
<div style="position:relative;border:1px solid {LINE};border-bottom:3px solid {c};background:{PANEL_2}">
  <img src="{IMG[h]}" style="width:100%;display:block;aspect-ratio:16/9;object-fit:cover">
  <div style="font:700 .95rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;text-transform:uppercase;
              padding:4px 8px;color:{TEXT};white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{esc(NAME[h])}</div>
</div>""")
        else:
            active = on_clock_pick and i == len(picks[team])
            border = f"2px solid {LIME}" if active else f"1px dashed {LINE}"
            txt = "PICKING" if active else f"PICK {i + 1}"
            slots.append(f"""
<div style="border:{border};background:{PANEL};aspect-ratio:16/11;display:flex;align-items:center;justify-content:center;
            font:700 .9rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{LIME if active else '#3b4555'}">{txt}</div>""")
    ban_imgs = "".join(
        f"<div title='{esc(NAME[h])}' style='position:relative;width:54px'>"
        f"<img src='{IMG[h]}' style='width:54px;aspect-ratio:16/9;object-fit:cover;filter:grayscale(1) brightness(.55);"
        f"border:1px solid {LINE}'><div style='position:absolute;left:0;right:0;top:50%;height:2px;background:{DIRE};"
        f"transform:rotate(-20deg)'></div></div>" for h in bans[team])
    return f"""
<div style="border:1px solid {LINE};background:{PANEL};padding:12px">
  <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px">
    <span style="font:800 1.3rem 'Barlow Condensed',sans-serif;letter-spacing:.08em;color:{c}">{esc(cfg[team])}</span>
    <span style="font:600 .8rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{MUTED}">PICKS {len(picks[team])}/5</span>
  </div>
  <div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px">{''.join(slots)}</div>
  <div style="margin-top:10px;font:600 .75rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{MUTED}">BANS</div>
  <div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:4px;min-height:32px">{ban_imgs}</div>
</div>"""


def rec_cards(recs, kind, team, angles_by_hero):
    """Top-3 suggestions for the team on the clock, as three broadcast cards in a row."""
    opp = "B" if team == "A" else "A"
    cards = []
    for rank_i, (_, r) in enumerate(recs.head(3).iterrows(), start=1):
        if kind == "pick":
            why = []
            if pd.notna(r.get("counters")):
                why.append(f"Counters {esc(r['counters'])}")
            if pd.notna(r.get("combos_with")):
                why.append(f"Pairs with {esc(r['combos_with'])}")
            why = [" &middot; ".join(why) or f"Hero win rate {r['hero_win_rate'] * 100:.1f}%"]
            caption = f"{esc(cfg[team])} WIN CHANCE"
        else:
            why = [f"{esc(cfg[opp])}'s strongest remaining pick"]
            caption = f"{esc(cfg[opp])} IF THEY GET IT"
        accent = LIME if rank_i == 1 else BLUE
        delta_c = LIME if r["gain"] >= 0 else DIRE
        cards.append(f"""
<div style="border:1px solid {LINE};border-top:3px solid {accent};background:{PANEL_2};display:flex;flex-direction:column">
  <div style="position:relative">
    <img src="{IMG[r['hero_id']]}" style="width:100%;display:block;aspect-ratio:16/8;object-fit:cover">
    <div style="position:absolute;left:0;top:0;background:{accent};color:#0A0D10;
                font:800 1.1rem 'Barlow Condensed',sans-serif;padding:2px 12px">{rank_i}</div>
  </div>
  <div style="padding:10px 14px 12px;display:flex;justify-content:space-between;gap:10px;align-items:flex-start">
    <div style="min-width:0">
      <div style="font:800 1.45rem 'Barlow Condensed',sans-serif;letter-spacing:.05em;text-transform:uppercase;
                  color:{TEXT};line-height:1.1">{esc(r['hero'])}</div>
      <div style="margin-top:6px">{angle_chips(angles_by_hero.loc[r['hero_id']], compact=True)}</div>
      <div style="font-size:.78rem;color:{MUTED};line-height:1.4;margin-top:4px">{'<br>'.join(why)}</div>
    </div>
    <div style="text-align:right;flex-shrink:0">
      <div style="font:800 1.9rem 'Barlow Condensed',sans-serif;color:{TEXT};line-height:1">{r['win_prob'] * 100:.1f}%</div>
      <div style="font:700 .85rem 'Barlow Condensed',sans-serif;letter-spacing:.1em;color:{delta_c}">{r['gain'] * 100:+.1f} PTS</div>
      <div style="font:600 .68rem 'Barlow Condensed',sans-serif;letter-spacing:.14em;color:{MUTED}">{caption}</div>
    </div>
  </div>
</div>""")
    return f"<div style='display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px'>{''.join(cards)}</div>"


def angle_board(pts_a):
    """Per-angle tug bars: who wins Meta, Counterpicks and Synergy, in win-rate points."""
    rows = []
    for angle in ANGLES:
        v = float(pts_a[angle])
        share_a = min(max(50 + v * 4, 8), 92)        # visual stretch so small edges stay visible
        leader = cfg["A"] if v > 0.05 else cfg["B"] if v < -0.05 else "EVEN"
        lead_c = color_of["A"] if v > 0.05 else color_of["B"] if v < -0.05 else MUTED
        rows.append(f"""
<div style="margin-bottom:14px" title="{esc(ANGLE_HELP[angle])}">
  <div style="display:flex;justify-content:space-between;align-items:baseline">
    <span style="font:800 1.05rem 'Barlow Condensed',sans-serif;letter-spacing:.14em;color:{ANGLE_COLORS[angle]}">{angle.upper()}</span>
    <span style="font:700 .85rem 'Barlow Condensed',sans-serif;letter-spacing:.1em;color:{lead_c}">{esc(leader)} {abs(v):.1f} PTS</span>
  </div>
  <div style="display:flex;height:12px;border:1px solid {LINE};margin-top:4px">
    <div style="width:{share_a:.1f}%;background:{color_of['A']}"></div>
    <div style="width:{100 - share_a:.1f}%;background:{color_of['B']}"></div>
  </div>
</div>""")
    return (f"<div class='panel' style='margin-top:44px'><div style='font:700 .8rem Barlow Condensed,sans-serif;"
            f"letter-spacing:.24em;color:{MUTED};margin-bottom:12px'>THREE ANGLES &middot; WIN-RATE POINTS</div>"
            + "".join(rows) + "</div>")


# ---------------------------------------------------------------- board
st.markdown(scorebar(), unsafe_allow_html=True)
st.markdown(advantage_bar(p_a), unsafe_allow_html=True)

left, right = st.columns(2, gap="small")
left.markdown(team_panel("A"), unsafe_allow_html=True)
right.markdown(team_panel("B"), unsafe_allow_html=True)
st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

mid = st.container()
with mid:
    if not done:
        team_side = side_of[next_team]
        if next_kind == "pick":
            recs = recommend_picks(model, featurizer, team_side, picks[next_team],
                                   picks["B" if next_team == "A" else "A"], cfg["rank"], candidates=available)
            heading = "RECOMMENDED PICKS"
        else:   # a ban denies the opponent's best pick
            opp = "B" if next_team == "A" else "A"
            recs = recommend_picks(model, featurizer, side_of[opp], picks[opp], picks[next_team],
                                   cfg["rank"], candidates=available)
            heading = f"SUGGESTED BANS &middot; DENY {esc(cfg[opp])}"
        st.markdown(f"""
<div style="display:flex;align-items:center;gap:18px;border:1px solid {LINE};border-left:6px solid {color_of[next_team]};
            background:{PANEL};padding:10px 18px;margin-bottom:10px">
  <div style="font:700 .8rem 'Barlow Condensed',sans-serif;letter-spacing:.24em;color:{MUTED}">ON THE CLOCK</div>
  <div style="font:800 1.8rem 'Barlow Condensed',sans-serif;letter-spacing:.06em;color:{TEXT}">
      {esc(cfg[next_team])} &middot; {next_kind.upper()}</div>
  <div style="margin-left:auto;font:700 .9rem 'Barlow Condensed',sans-serif;letter-spacing:.2em;color:{LIME}">{heading}</div>
</div>""", unsafe_allow_html=True)
        if next_kind == "pick":
            ang = candidate_angles(model, featurizer, team_side, picks[next_team],
                                   picks["B" if next_team == "A" else "A"], cfg["rank"], recs["hero_id"].head(3))
        else:
            ang = candidate_angles(model, featurizer, side_of[opp], picks[opp], picks[next_team],
                                   cfg["rank"], recs["hero_id"].head(3))
        st.markdown(rec_cards(recs, next_kind, next_team, ang.set_index("hero_id")), unsafe_allow_html=True)

        if not broadcast:
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            c_sel, b1, b2, b3, b4 = st.columns([3, 1, 1, 1, 1], vertical_alignment="bottom")
            choice = c_sel.selectbox(f"Hero {cfg[next_team]} {next_kind}s", [None] + available,
                                     format_func=lambda h: "Select hero..." if h is None else NAME[h],
                                     key=f"sel_{len(actions)}")
            if b1.button("Lock in", type="primary", disabled=choice is None, width="stretch"):
                actions.append(int(choice))
                st.rerun()
            if b2.button("Take #1", help="Lock the model's top suggestion", width="stretch"):
                actions.append(int(recs.iloc[0]["hero_id"]))
                st.rerun()
            if b3.button("Undo", disabled=not actions, width="stretch"):
                actions.pop()
                st.rerun()
            if b4.button("Reset", disabled=not actions, width="stretch"):
                actions.clear()
                st.rerun()
    else:
        radiant = picks["A"] if side_of["A"] == "radiant" else picks["B"]
        dire = picks["B"] if side_of["A"] == "radiant" else picks["A"]
        winner, wp = (cfg["A"], p_a) if p_a >= 0.5 else (cfg["B"], 1 - p_a)
        reveal, why_col = st.columns([2, 3], gap="medium")
        reveal.markdown(f"""
<div class="panel" style="text-align:center;border-top:3px solid {LIME};padding:26px 22px;min-height:260px">
  <div style="font:700 .85rem 'Barlow Condensed',sans-serif;letter-spacing:.3em;color:{MUTED}">POST-DRAFT PROJECTION</div>
  <div style="font:800 3.6rem 'Barlow Condensed',sans-serif;letter-spacing:.04em;color:{TEXT};line-height:1.05">{esc(winner)}</div>
  <div style="font:800 2.2rem 'Barlow Condensed',sans-serif;color:{LIME}">{wp * 100:.1f}% TO WIN</div>
  <div style="color:{MUTED};font-size:.85rem;margin-top:6px">Draft only. Player skill and in-game play decide the rest:
  the model predicts the winner about 56 % of the time on unseen matches.</div>
</div>""", unsafe_allow_html=True)
        pts_a = team_angles(model, featurizer, radiant, dire, cfg["rank"], side_of["A"])
        with why_col:
            t1, t2 = st.columns([1, 1])
            t1.plotly_chart(triangle_chart(pts_a, -pts_a, cfg["A"], cfg["B"], color_of["A"], color_of["B"],
                                           height=320, title="WHERE THE EDGE COMES FROM"), width="stretch")
            t2.markdown(angle_board(pts_a), unsafe_allow_html=True)
        if not broadcast:
            c1, c2 = st.columns(2)
            if c1.button("Undo last pick", width="stretch"):
                actions.pop()
                st.rerun()
            if c2.button("New draft", type="primary", width="stretch"):
                actions.clear()
                st.rerun()

# ---------------------------------------------------------------- live three angles
if not done and (picks["A"] or picks["B"]):
    radiant = picks["A"] if side_of["A"] == "radiant" else picks["B"]
    dire = picks["B"] if side_of["A"] == "radiant" else picks["A"]
    pts_a = team_angles(model, featurizer, radiant, dire, cfg["rank"], side_of["A"])
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    t1, t2 = st.columns([1, 1])
    t1.plotly_chart(triangle_chart(pts_a, -pts_a, cfg["A"], cfg["B"], color_of["A"], color_of["B"],
                                   height=330, title="THREE ANGLES  (LIVE)"), width="stretch")
    t2.markdown(angle_board(pts_a), unsafe_allow_html=True)

# ---------------------------------------------------------------- advantage over the draft
if actions:
    xs, ys, labels = [0], [prob_a({"A": [], "B": []}) * 100], ["Start"]
    for n in range(1, len(actions) + 1):
        team, kind = SEQUENCE[n - 1]
        if kind == "pick":
            xs.append(n)
            ys.append(prob_a(state_after(n)[0]) * 100)
            labels.append(f"{cfg[team]} pick: {NAME[actions[n - 1]]}")
    fig = go.Figure()
    fig.add_hrect(y0=50, y1=80, fillcolor=color_of["A"], opacity=0.05, line_width=0)
    fig.add_hrect(y0=20, y1=50, fillcolor=color_of["B"], opacity=0.05, line_width=0)
    fig.add_hline(y=50, line_dash="dot", line_color=MUTED)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=BLUE, width=3, shape="hv"),
                             marker=dict(size=9, color=BLUE), text=labels,
                             hovertemplate="%{text}<br>" + cfg["A"] + " %{y:.1f}%<extra></extra>"))
    lo, hi = min(ys + [45]) - 3, max(ys + [55]) + 3
    fig.update_layout(title=f"DRAFT MOMENTUM  ({cfg['A']} WIN PROBABILITY AFTER EACH PICK)", height=270,
                      xaxis=dict(title="Draft action", range=[-0.5, 24.5], dtick=2),
                      yaxis=dict(title=f"{cfg['A']} %", range=[lo, hi]), showlegend=False)
    st.plotly_chart(fig, width="stretch")

if not broadcast:
    with st.expander("How this screen works"):
        st.markdown(
            "- The operator enters each ban and pick as it happens on stage, in a simplified Captains Mode order "
            "(14 bans, 10 picks).\n"
            "- After every pick, the final model (Logistic Regression, trained on ranked matches from Crusader to Divine) "
            "re-estimates both teams' win chances from the heroes picked so far.\n"
            "- **Recommended picks** rank every hero still available by the win chance it would give the team "
            "on the clock. **Suggested bans** are the opponent's best available picks.\n"
            "- **The three angles** split the model's estimate into **Meta** (what each hero brings on its own in the current patch), "
            "**Counterpicks** (our heroes against their specific heroes) and **Synergy** (pairs of heroes on the "
            "same team). Values are win-rate points; the three angles add up to the model's estimate.\n"
            "- Limitations: the model learned from public ranked games, not professional matches, and it does "
            "not use bans as inputs; banned heroes are only removed from the suggestions. Early in the draft the "
            "probabilities stay close to 50 %, and the ranking of heroes is more informative than the exact value.")
footer()
