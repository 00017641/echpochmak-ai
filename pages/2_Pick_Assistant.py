"""Pick Assistant: enter the draft step by step and get the best next pick, explained by the three angles."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from app_utils import MODEL_BRACKETS, BRACKETS, DIRE_COLOR, RADIANT_COLOR, load_heroes, load_model, page_setup
from theme import angle_chips, footer, page_header, section, triangle_chart
from angles import candidate_angles, team_angles
from draft_assistant import predict_draft, recommend_picks
from draft_features import ROLES

page_setup("Pick Assistant")
model, featurizer = load_model()
heroes = load_heroes()
NAME = dict(zip(heroes["id"], heroes["localized_name"]))
IMG = dict(zip(heroes["id"], heroes["img_url"]))
ICON = dict(zip(heroes["id"], heroes["icon_url"]))
ALL_IDS = list(heroes["id"])            # sorted by name
MEDALS = MODEL_BRACKETS                        # the model was trained on Crusader to Divine
MEDAL_NUMBER = {name: number for number, name in BRACKETS.items()}   # "Legend" -> 5

# ---------------------------------------------------------------- state
S = st.session_state
S.setdefault("step", 1)
S.setdefault("draft", {"medal": "Legend", "stars": 3, "side": "Radiant", "enemy": [], "mine": [],
                       "roles": [], "attack": "Any", "attrs": []})
D = S.draft
STEPS = ["Rank", "Side", "Enemy", "Your team", "Role", "Picks"]


def go_to(step):
    S.step = step


def hero_strip(ids, color):
    """Row of hero portraits with names."""
    if not ids:
        st.caption("No heroes yet")
        return
    cols = st.columns(5)
    for col, h in zip(cols, ids):
        col.image(IMG[h], width="stretch")
        col.markdown(f"<div style='text-align:center;color:{color};font-weight:600'>{NAME[h]}</div>",
                     unsafe_allow_html=True)


def gauge(prob, title):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": title.upper(), "font": {"family": "Barlow Condensed", "size": 18}},
        gauge={"axis": {"range": [30, 70]},
               "bar": {"color": RADIANT_COLOR if prob >= 0.5 else DIRE_COLOR},
               "bgcolor": "#10151C", "bordercolor": "#232B36",
               "steps": [{"range": [30, 50], "color": "rgba(255,74,43,0.12)"}, {"range": [50, 70], "color": "rgba(155,226,45,0.12)"}],
               "threshold": {"line": {"color": "#E8ECF1", "width": 3}, "value": 50}}))
    fig.update_layout(height=250, margin=dict(t=60, b=10, l=30, r=30))
    return fig


def bind(field):
    """Give a widget a session key seeded from the saved draft, so values survive step changes."""
    key = f"w_{field}"
    if key not in S:
        S[key] = D[field]
    return key


def save(field):
    D[field] = S[f"w_{field}"]


def rank_tier():
    return MEDAL_NUMBER[D["medal"]] * 10 + D["stars"]


page_header("For players", "Pick Assistant",
            "Enter your rank, side and the heroes already picked. The model ranks every available hero by the win chance it gives your team.")
tab_assist, tab_match = st.tabs(["Pick assistant (step by step)", "Full match predictor"])

# ================================================================ step-by-step assistant
with tab_assist:
    st.progress(S.step / len(STEPS), text=f"Step {S.step} of {len(STEPS)}: **{STEPS[S.step - 1]}**")
    crumbs = st.columns(len(STEPS))
    for i, (col, name) in enumerate(zip(crumbs, STEPS), start=1):
        label = f"{i:02d}  {name}"
        col.button(label, key=f"crumb{i}", on_click=go_to, args=(i,), width="stretch",
                   disabled=i > S.step)
    st.markdown("---")

    # ---- step 1: rank
    if S.step == 1:
        st.subheader("1 · What is your rank?")
        st.caption("Hero strength and counters differ by skill level; the rank is a model input.")
        st.select_slider("Medal", MEDALS, key=bind("medal"), on_change=save, args=("medal",))
        st.radio("Stars", [1, 2, 3, 4, 5], horizontal=True, format_func=lambda s: f"{s} STAR" if s == 1 else f"{s} STARS",
                 key=bind("stars"), on_change=save, args=("stars",))
        st.info(f"Rank tier used by the model: **{rank_tier()}** ({D['medal']} {D['stars']})")
        st.button("Next →", type="primary", on_click=go_to, args=(2,))

    # ---- step 2: side
    elif S.step == 2:
        st.subheader("2 · Which side are you on?")
        st.radio("Side", ["Radiant", "Dire"], horizontal=True, captions=["bottom-left base", "top-right base"],
                 key=bind("side"), on_change=save, args=("side",))
        color = RADIANT_COLOR if D["side"] == "Radiant" else DIRE_COLOR
        st.markdown(f"<h3 style='color:{color}'>You play for the {D['side']}</h3>", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 6])
        c1.button("← Back", on_click=go_to, args=(1,))
        c2.button("Next →", type="primary", on_click=go_to, args=(3,))

    # ---- step 3: enemy heroes
    elif S.step == 3:
        st.subheader("3 · Which heroes has the enemy picked?")
        st.multiselect("Enemy heroes (up to 5)", [h for h in ALL_IDS if h not in D["mine"]],
                       max_selections=5, format_func=NAME.get, placeholder="Type a hero name...",
                       key=bind("enemy"), on_change=save, args=("enemy",))
        hero_strip(D["enemy"], DIRE_COLOR if D["side"] == "Radiant" else RADIANT_COLOR)
        c1, c2 = st.columns([1, 6])
        c1.button("← Back", on_click=go_to, args=(2,))
        c2.button("Next →", type="primary", on_click=go_to, args=(4,))

    # ---- step 4: own team
    elif S.step == 4:
        st.subheader("4 · Which heroes has your team picked?")
        st.caption("Leave a slot free: that is the pick we will recommend.")
        st.multiselect("Your team's heroes (up to 4)", [h for h in ALL_IDS if h not in D["enemy"]],
                       max_selections=4, format_func=NAME.get, placeholder="Type a hero name...",
                       key=bind("mine"), on_change=save, args=("mine",))
        hero_strip(D["mine"], RADIANT_COLOR if D["side"] == "Radiant" else DIRE_COLOR)
        c1, c2 = st.columns([1, 6])
        c1.button("← Back", on_click=go_to, args=(3,))
        c2.button("Next →", type="primary", on_click=go_to, args=(5,))

    # ---- step 5: role filter
    elif S.step == 5:
        st.subheader("5 · What does your team still need?")
        mine_roles = pd.Series([r for h in D["mine"] for r in heroes.set_index("id").loc[h, "roles"]]).value_counts()
        if not mine_roles.empty:
            st.caption("Roles your team already has: " + ", ".join(f"{r} ×{n}" for r, n in mine_roles.items()))
        st.multiselect("Hero must have at least one of these roles (empty = any)", ROLES,
                       key=bind("roles"), on_change=save, args=("roles",))
        c1, c2 = st.columns(2)
        c1.radio("Attack type", ["Any", "Melee", "Ranged"], horizontal=True,
                 key=bind("attack"), on_change=save, args=("attack",))
        c2.multiselect("Primary attribute (empty = any)", ["str", "agi", "int", "all"],
                       format_func={"str": "Strength", "agi": "Agility", "int": "Intelligence", "all": "Universal"}.get,
                       key=bind("attrs"), on_change=save, args=("attrs",))
        c1, c2 = st.columns([1, 6])
        c1.button("← Back", on_click=go_to, args=(4,))
        c2.button("Get recommendations", type="primary", on_click=go_to, args=(6,))

    # ---- step 6: results
    else:
        side = D["side"].lower()
        if len(D["mine"]) >= 5:
            st.success("Your team is complete. See the **Full match predictor** tab for the final win chance.")
            st.button("← Back", on_click=go_to, args=(4,))
            st.stop()

        pool = heroes
        if D["roles"]:
            pool = pool[pool["roles"].apply(lambda r: any(x in r for x in D["roles"]))]
        if D["attack"] != "Any":
            pool = pool[pool["attack_type"] == D["attack"]]
        if D["attrs"]:
            pool = pool[pool["primary_attr"].isin(D["attrs"])]
        recs = recommend_picks(model, featurizer, side, D["mine"], D["enemy"], rank_tier(), candidates=pool["id"])
        current = recs.attrs["current_win_prob"]

        top_left, top_right = st.columns([1, 2])
        with top_left:
            st.plotly_chart(gauge(current, "Your win chance now"), width="stretch")
        with top_right:
            st.markdown(f"**{D['medal']} {D['stars']} · {D['side']}**")
            st.markdown("**Enemy:** " + (", ".join(NAME[h] for h in D["enemy"]) or "none yet"))
            st.markdown("**Your team:** " + (", ".join(NAME[h] for h in D["mine"]) or "none yet"))
            filters = [", ".join(D["roles"]) or None, None if D["attack"] == "Any" else D["attack"],
                       ", ".join(D["attrs"]) or None]
            st.markdown("**Filters:** " + (" · ".join(f for f in filters if f) or "none") +
                        f" ({len(recs)} heroes considered)")
            if recs.empty:
                st.warning("No hero matches these filters. Go back and loosen them.")
                st.stop()

        section("Top 5 picks")
        top_angles = candidate_angles(model, featurizer, side, D["mine"], D["enemy"], rank_tier(),
                                      recs["hero_id"].head(5)).set_index("hero_id")
        cards = st.columns(5)
        for col, (_, r) in zip(cards, recs.head(5).iterrows()):
            with col:
                st.image(IMG[r["hero_id"]], width="stretch")
                st.markdown(f"#### {r['hero']}")
                st.metric("Win chance", f"{r['win_prob']:.1%}", f"{r['gain']:+.1%}")
                st.markdown(angle_chips(top_angles.loc[r["hero_id"]], compact=True), unsafe_allow_html=True)
                reasons = []
                if "counters" in r and pd.notna(r.get("counters")):
                    reasons.append(f"Counters **{r['counters']}**")
                if "combos_with" in r and pd.notna(r.get("combos_with")):
                    reasons.append(f"Pairs with **{r['combos_with']}**")
                st.caption(" · ".join(reasons) or f"Hero win rate {r['hero_win_rate']:.1%}")
                if st.button("Lock in", key=f"lock{r['hero_id']}", width="stretch"):
                    D["mine"] = D["mine"] + [int(r["hero_id"])]
                    st.rerun()

        left, right = st.columns([3, 2])
        with left:
            top15 = recs.head(15).iloc[::-1]
            fig = px.bar(top15, x="win_prob", y="hero", orientation="h", color="gain",
                         color_continuous_scale="RdYlGn", range_color=[-0.1, 0.1],
                         title="Top 15 candidates", labels={"win_prob": "Your win chance", "hero": "", "gain": "Change"})
            fig.add_vline(x=current, line_dash="dash", annotation_text="now")
            fig.update_xaxes(tickformat=".0%")
            st.plotly_chart(fig, width="stretch")
        with right:
            section("Picks to avoid")
            for _, r in recs.tail(5).iloc[::-1].iterrows():
                st.markdown(f"<img src='{ICON[r['hero_id']]}' width=22> {r['hero']}: "
                            f"{r['win_prob']:.1%} ({r['gain']:+.1%})", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("**Enemy picked again?**")
            more = st.selectbox("Add an enemy hero", [None] + [h for h in ALL_IDS if h not in D["enemy"] + D["mine"]],
                                format_func=lambda h: "choose..." if h is None else NAME[h],
                                disabled=len(D["enemy"]) >= 5)
            if more is not None:
                D["enemy"] = D["enemy"] + [more]
                st.rerun()

        with st.expander(f"All {len(recs)} candidates"):
            table = recs.assign(icon=recs["hero_id"].map(ICON))
            cols = ["icon", "hero", "win_prob", "gain", "hero_win_rate"] + \
                   [c for c in ["counters", "counter_pts", "combos_with", "synergy_pts"] if c in table]
            st.dataframe(table[cols], hide_index=True, width="stretch", column_config={
                "icon": st.column_config.ImageColumn("", width="small"),
                "win_prob": st.column_config.ProgressColumn("Win chance", format="%.3f", min_value=0.3, max_value=0.7),
                "gain": st.column_config.NumberColumn("Change", format="%+.3f"),
                "hero_win_rate": st.column_config.NumberColumn("Hero win rate", format="%.3f"),
                "counter_pts": st.column_config.NumberColumn("Counter pts", format="%+.1f"),
                "synergy_pts": st.column_config.NumberColumn("Synergy pts", format="%+.1f")})

        c1, c2, _ = st.columns([1, 1, 4])
        c1.button("← Change filters", on_click=go_to, args=(5,))
        if c2.button("New draft"):
            S.pop("draft")
            for k in [k for k in S.keys() if str(k).startswith("w_")]:
                del S[k]
            S.step = 1
            st.rerun()
        st.caption("Win chances come from the Logistic Regression model (test accuracy ≈ 56 %). The draft gives an "
                   "edge, not a guarantee: early in the draft probabilities stay close to 50 %, and the ranking of "
                   "heroes matters more than the exact numbers.")

# ================================================================ full match predictor
with tab_match:
    st.subheader("Who wins this draft?")
    c1, c2 = st.columns(2)
    radiant = c1.multiselect("Radiant heroes", ALL_IDS, max_selections=5, format_func=NAME.get, key="fm_r")
    dire = c2.multiselect("Dire heroes", [h for h in ALL_IDS if h not in radiant], max_selections=5,
                          format_func=NAME.get, key="fm_d")
    medal = st.select_slider("Average rank", MEDALS, value="Legend", key="fm_rank")
    tier = MEDAL_NUMBER[medal] * 10 + 3
    with c1:
        hero_strip(radiant, RADIANT_COLOR)
    with c2:
        hero_strip(dire, DIRE_COLOR)

    if radiant or dire:
        p = predict_draft(model, featurizer, radiant, dire, tier)
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge(p, "Radiant win chance"), width="stretch")
        g2.plotly_chart(gauge(1 - p, "Dire win chance"), width="stretch")

        pts = team_angles(model, featurizer, radiant, dire, tier, "radiant")
        t1, t2 = st.columns([1, 1])
        t1.plotly_chart(triangle_chart(pts, -pts, "Radiant", "Dire", RADIANT_COLOR, DIRE_COLOR, height=330),
                        width="stretch")
        with t2:
            section("Why")
            st.markdown("Radiant's edge on each angle, in win-rate points (negative = Dire's edge):")
            st.markdown(angle_chips(pts), unsafe_allow_html=True)
            st.caption("Meta: what each hero brings on its own this patch. Counterpicks: heroes against the enemy's heroes. "
                       "Synergy: pairs of heroes on the same team. Together they add up to the model's estimate.")

        if radiant and dire:
            idx = featurizer.index
            grid = np.array([[(featurizer.counter[idx[r], idx[d]] - featurizer.counter[idx[d], idx[r]]) / 2 * 100
                              for d in dire] for r in radiant])
            fig = px.imshow(grid, x=[NAME[d] for d in dire], y=[NAME[r] for r in radiant], text_auto=".1f",
                            color_continuous_scale="RdYlGn", zmin=-5, zmax=5, aspect="auto",
                            labels={"x": "Dire hero", "y": "Radiant hero", "color": "Points"},
                            title="Matchup grid: extra win-rate points for the Radiant hero against each Dire hero")
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("Pick heroes for either team to see the prediction.")
footer()
