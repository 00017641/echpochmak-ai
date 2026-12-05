"""Interactive view of every preprocessing choice: cleaning, smoothing, scaling, split and features."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

from app_utils import MIN_RANK_TIER, clean_data, clean_matches, hero_names, load_matches, load_model, page_setup, split
from theme import footer, page_header, section
from draft_features import logit, sigmoid

page_setup("Preprocessing")
page_header("Analyst · Preparation", "Preprocessing",
            "Each tab is one preparation step from the notebook. Change the settings to see why the chosen option was used.")

raw = load_matches()
t_clean, t_smooth, t_feat, t_scale, t_split = st.tabs(
    ["1 · Cleaning", "2 · Smoothing win rates", "3 · Feature engineering", "4 · Scaling", "5 · Train/test split"])

# ---------------- cleaning
with t_clean:
    st.markdown("Very short games are usually **abandoned** (a player disconnected), so their result says "
                "nothing about the draft. Choose the cut-off; the notebook uses **15 minutes**.")
    cutoff = st.slider("Remove matches shorter than (minutes)", 0, 30, 15)
    drop_low = st.toggle("Remove Herald and Guardian (the two lowest skill brackets)", value=True,
                         help="The model is built for a championship, so it learns from Crusader-level players and above.")
    clean, log = clean_matches(raw, cutoff, MIN_RANK_TIER if drop_low else 0)
    left, right = st.columns([1, 2])
    with left:
        st.dataframe(log, hide_index=True, width="stretch")
        st.metric("Matches kept", f"{len(clean):,}", f"{len(clean) - len(raw):,}")
        st.metric("Radiant win rate after cleaning", f"{clean['radiant_win'].mean():.2%}")
    with right:
        fig = px.histogram(raw[raw["duration_min"] < 40], x="duration_min", nbins=80,
                           title="Short end of the duration distribution",
                           labels={"duration_min": "Duration (minutes)"})
        fig.add_vline(x=cutoff, line_color="red", line_dash="dash", annotation_text="cut-off")
        st.plotly_chart(fig, width="stretch")
    st.info("Missing values: none were found in any column. Rows with a missing result or draft would be "
            "**dropped, not imputed**, because inventing a hero or a match result would create fake data. "
            "Long games (IQR outliers above ~65 min) are real matches and are kept.")

# ---------------- smoothing
with t_smooth:
    _, f = load_model()
    names = hero_names()
    by_name = {v: k for k, v in names.items()}
    st.markdown(r"A pair of heroes seen in only a few games has an unreliable win rate. Every win rate is "
                r"shrunk towards its expected value with *m* pseudo-games: "
                r"$\widehat{wr} = \frac{wins + m \cdot prior}{games + m}$. The notebook uses **m = 30** for pairs.")
    c1, c2 = st.columns(2)
    hero = c1.selectbox("Hero", sorted(by_name), index=sorted(by_name).index("Pudge"))
    m_new = c2.slider("Smoothing strength m (pseudo-games)", 0, 300, 30, step=5)

    i = f.index[by_name[hero]]
    strength = logit(f.hero_wr)
    expected = sigmoid(strength - strength[i])                 # row hero vs our hero, from strength only
    games = f.vs_games[:, i]
    wins = f.counter[:, i] * (games + f.m_pair) + games * expected   # recover raw wins from the saved matrix
    raw_eff = np.where(games > 0, (wins / np.maximum(games, 1) - expected) * 100, 0)
    new_eff = (wins - games * expected) / (games + m_new) * 100
    pos = {f.index[h]: n for h, n in names.items()}
    tab = pd.DataFrame({"hero": [pos[j] for j in range(f.n)], "games": games.astype(int),
                        "raw effect": raw_eff, "smoothed effect": new_eff}).drop(index=i)

    fig = px.scatter(tab, x="games", y=["raw effect", "smoothed effect"], hover_name="hero",
                     title=f"Counter effect against {hero}: raw vs smoothed (m = {m_new})",
                     labels={"value": "Extra win rate (points)", "games": "Games in the pair", "variable": ""})
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Top 5 counters to {hero}** with raw vs smoothed effects. With m = 0, pairs with few "
                "games jump to the top by luck; smoothing pulls them back.")
    c1, c2 = st.columns(2)
    c1.caption("Ranked by raw effect")
    c1.dataframe(tab.nlargest(5, "raw effect").round(2), hide_index=True, width="stretch")
    c2.caption("Ranked by smoothed effect")
    c2.dataframe(tab.nlargest(5, "smoothed effect").round(2), hide_index=True, width="stretch")

# ---------------- feature engineering
with t_feat:
    st.markdown("""
| Group | Features | Captures |
|---|---|---|
| Draft one-hot | `hero_<id>` = +1 Radiant, −1 Dire (127 columns) | which heroes are in the game |
| Hero strength | `radiant_strength`, `dire_strength`, `diff_strength` | individual hero power |
| Counters | `counter_score` | how much Radiant's heroes beat Dire's beyond their strength |
| Synergy | `radiant_synergy`, `dire_synergy`, `diff_synergy` | how well heroes combine inside a team |
| Composition | `diff_n_melee`, `diff_n_carry`, `diff_n_support`, … `diff_avg_move_speed`, … | team balance |
| Skill | `avg_rank_tier` | the bracket of the match |

**Leakage protection:** training features use **5-fold out-of-fold** encoding: each match's counter and synergy
statistics are learned from the other folds only. Validation and test use statistics from the training set.""")
    _, f = load_model()
    clean, _ = clean_data()
    train, val, _ = split(clean)
    sample = val.sample(5, random_state=1)
    X = f.transform(list(sample["radiant_team"]), list(sample["dire_team"]), sample["avg_rank_tier"])
    names = hero_names()
    preview = pd.DataFrame({
        "Radiant": [", ".join(names[h] for h in t) for t in sample["radiant_team"]],
        "Dire": [", ".join(names[h] for h in t) for t in sample["dire_team"]],
        "Radiant won": sample["radiant_win"].map({1: "yes", 0: "no"}).to_numpy()})
    st.markdown("**Five validation matches and their engineered features:**")
    st.dataframe(preview, hide_index=True, width="stretch")
    st.dataframe(X[[c for c in X.columns if not c.startswith("hero_")]].round(3), width="stretch")

# ---------------- scaling
with t_scale:
    st.markdown("Logistic Regression needs scaled features (its L2 penalty and solver depend on feature scale); "
                "tree models do not, because their splits are unchanged by rescaling. Only the 22 engineered "
                "features are standardised; hero columns are already −1 / 0 / +1.")
    _, f = load_model()
    clean, _ = clean_data()
    sample = clean.sample(5000, random_state=0)
    X = f.transform(list(sample["radiant_team"]), list(sample["dire_team"]), sample["avg_rank_tier"])
    dense = [c for c in X.columns if not c.startswith("hero_")]
    chosen = st.multiselect("Features to compare", dense,
                            default=["avg_rank_tier", "diff_avg_move_speed", "diff_strength", "counter_score"])
    if chosen:
        scaled = pd.DataFrame(StandardScaler().fit_transform(X[chosen]), columns=chosen)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.box(X[chosen].melt(), x="variable", y="value", title="Before scaling",
                               labels={"variable": ""}), width="stretch")
        c2.plotly_chart(px.box(scaled.melt(), x="variable", y="value", title="After StandardScaler",
                               labels={"variable": ""}), width="stretch")
        st.dataframe(pd.DataFrame({"mean before": X[chosen].mean(), "std before": X[chosen].std(),
                                   "mean after": scaled.mean(), "std after": scaled.std()}).round(3),
                     width="stretch")

# ---------------- split
with t_split:
    clean, _ = clean_data()
    train, val, test = split(clean)
    sizes = pd.DataFrame({"set": ["Training", "Validation", "Test"],
                          "matches": [len(train), len(val), len(test)],
                          "radiant_win_rate": [d["radiant_win"].mean() for d in (train, val, test)],
                          "mean_rank": [d["avg_rank_tier"].mean() for d in (train, val, test)]})
    c1, c2 = st.columns([1, 1])
    c1.plotly_chart(px.pie(sizes, names="set", values="matches", title="70 / 15 / 15 split", hole=0.4),
                    width="stretch")
    c2.markdown("Stratified by result, so every set keeps the same win rate. The split is made **before** "
                "feature engineering so test matches never influence the hero statistics.")
    c2.dataframe(sizes.round(3), hide_index=True, width="stretch")
footer()
