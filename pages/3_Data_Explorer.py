"""Interactive dashboard for exploring the matches, heroes, matchups and correlations."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import BRACKETS, MODEL_BRACKETS, clean_data, hero_names, hero_stats, load_model, page_setup
from theme import footer, page_header, section

page_setup("Data Explorer")
page_header("Analyst · Data", "Data Explorer",
            "Clean ranked All Pick matches from OpenDota (Crusader to Divine). Filter by skill bracket and duration; every chart and statistic updates.")

clean, _ = clean_data()

# ---------------- sidebar filters
st.sidebar.header("Filters")
brackets = st.sidebar.multiselect("Rank brackets", MODEL_BRACKETS, default=MODEL_BRACKETS)
dur = st.sidebar.slider("Match duration (minutes)", 15, int(clean["duration_min"].max()) + 1,
                        (15, int(clean["duration_min"].max()) + 1))
data = clean[clean["bracket"].isin(brackets) & clean["duration_min"].between(*dur)]
st.sidebar.metric("Matches selected", f"{len(data):,}")
if data.empty:
    st.warning("No matches match these filters.")
    st.stop()

tab_overview, tab_heroes, tab_matchups, tab_corr = st.tabs(
    ["Overview", "Heroes", "Matchups (counters & synergy)", "Correlations"])

# ---------------- overview
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches", f"{len(data):,}")
    c2.metric("Radiant win rate", f"{data['radiant_win'].mean():.1%}")
    c3.metric("Median duration", f"{data['duration_min'].median():.1f} min")
    c4.metric("Average rank tier", f"{data['avg_rank_tier'].mean():.1f}")

    st.markdown("##### Summary statistics")
    cols = ["duration_min", "avg_rank_tier", "num_rank_tier"]
    stats = data[cols].describe().T
    stats["variance"] = data[cols].var()
    stats["skew"] = data[cols].skew()
    st.dataframe(stats.round(2), width="stretch")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(data, x="duration_min", nbins=70, color_discrete_sequence=["steelblue"],
                           title="Match duration", labels={"duration_min": "Duration (minutes)"})
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.box(data, x="bracket", y="duration_min", category_orders={"bracket": list(BRACKETS.values())},
                     title="Duration by rank bracket", labels={"duration_min": "Duration (minutes)", "bracket": ""})
        st.plotly_chart(fig, width="stretch")

    by = (data.groupby("bracket").agg(matches=("match_id", "size"), radiant_win_rate=("radiant_win", "mean"))
              .reindex([b for b in BRACKETS.values() if b in brackets]).reset_index())
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.bar(by, x="bracket", y="matches", title="Matches per rank bracket",
                               labels={"bracket": ""}), width="stretch")
    with right:
        fig = px.bar(by, x="bracket", y="radiant_win_rate", title="Radiant win rate per bracket",
                     labels={"bracket": "", "radiant_win_rate": "Radiant win rate"}, range_y=[0.4, 0.6])
        fig.add_hline(y=0.5, line_dash="dash", line_color="red")
        st.plotly_chart(fig, width="stretch")

# ---------------- heroes
with tab_heroes:
    hs = hero_stats(tuple(data["match_id"]))
    min_picks = st.slider("Minimum picks to show a hero", 0, 5000, 500, step=100)
    attr = st.multiselect("Primary attribute", ["str", "agi", "int", "all"], default=["str", "agi", "int", "all"])
    view = hs[(hs["picks"] >= min_picks) & hs["primary_attr"].isin(attr)]

    fig = px.scatter(view, x="pick_rate", y="win_rate", color="primary_attr", hover_name="localized_name",
                     size="picks", size_max=18, title="Pick rate vs win rate (hover for the hero)",
                     labels={"pick_rate": "Pick rate (share of matches)", "win_rate": "Win rate"})
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, width="stretch")

    order = st.radio("Sort heroes by", ["win_rate", "pick_rate", "picks"], horizontal=True)
    table = view.sort_values(order, ascending=False)[
        ["icon_url", "localized_name", "primary_attr", "attack_type", "picks", "pick_rate", "win_rate"]]
    st.dataframe(table, width="stretch", hide_index=True, height=420, column_config={
        "icon_url": st.column_config.ImageColumn("", width="small"),
        "localized_name": "Hero",
        "pick_rate": st.column_config.ProgressColumn("Pick rate", format="%.3f", min_value=0, max_value=0.3),
        "win_rate": st.column_config.NumberColumn("Win rate", format="%.3f"),
    })

    fig = px.box(view, x="primary_attr", y="win_rate", points="all", hover_name="localized_name",
                 title="Hero win rate by primary attribute", labels={"primary_attr": "", "win_rate": "Win rate"})
    st.plotly_chart(fig, width="stretch")

# ---------------- matchups
with tab_matchups:
    _, featurizer = load_model()
    names = hero_names()
    by_name = {v: k for k, v in names.items()}
    st.caption("Counter and synergy effects are the extra win rate (in percentage points) beyond the two heroes' "
               "individual strength, learned from the training matches and smoothed for rare pairs.")
    hero = st.selectbox("Choose a hero", sorted(by_name), index=sorted(by_name).index("Pudge"))
    i = featurizer.index[by_name[hero]]
    pos_name = {featurizer.index[h]: n for h, n in names.items()}
    vs = pd.DataFrame({"hero": [pos_name[j] for j in range(featurizer.n)],
                       "counters_it": featurizer.counter[:, i] * 100,     # row hero vs our hero
                       "it_counters": featurizer.counter[i, :] * 100,
                       "synergy": featurizer.synergy[i, :] * 100,
                       "games_vs": featurizer.vs_games[i, :], "games_with": featurizer.with_games[i, :]})
    vs = vs[vs["hero"] != hero]
    k = st.slider("How many heroes to show", 5, 20, 10)
    c1, c2, c3 = st.columns(3)
    for col, metric, title, color in [
        (c1, "counters_it", f"Best counters to {hero}", "indianred"),
        (c2, "it_counters", f"Heroes {hero} counters", "seagreen"),
        (c3, "synergy", f"Best partners for {hero}", "royalblue"),
    ]:
        top = vs.nlargest(k, metric).iloc[::-1]
        fig = px.bar(top, x=metric, y="hero", orientation="h", title=title, color_discrete_sequence=[color],
                     hover_data=["games_vs", "games_with"], labels={metric: "Effect (win-rate points)", "hero": ""})
        col.plotly_chart(fig, width="stretch")

# ---------------- correlations
with tab_corr:
    _, featurizer = load_model()
    sample = data.sample(min(len(data), 30000), random_state=0)
    X = featurizer.transform(list(sample["radiant_team"]), list(sample["dire_team"]), sample["avg_rank_tier"])
    dense = [c for c in X.columns if not c.startswith("hero_")]
    default = ["diff_strength", "counter_score", "diff_synergy", "diff_n_support", "diff_n_carry",
               "diff_n_melee", "diff_avg_move_speed", "avg_rank_tier"]
    chosen = st.multiselect("Features", dense, default=default)
    frame = X[chosen].assign(radiant_win=sample["radiant_win"].to_numpy(),
                             duration_min=sample["duration_min"].to_numpy())
    corr = frame.corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title=f"Correlation matrix ({len(sample):,} matches, features from the training statistics)")
    fig.update_layout(height=600)
    st.plotly_chart(fig, width="stretch")
    target = corr["radiant_win"].drop("radiant_win").sort_values()
    st.plotly_chart(px.bar(target, orientation="h", title="Correlation with Radiant win",
                           labels={"value": "Pearson r", "index": ""}), width="stretch")
    st.caption("Note: duration is shown for exploration only. It is not known before the game, "
               "so it is never used as a model feature.")
footer()
