"""Shared loading and helper functions for the Streamlit app.

Everything heavy is cached, so each page loads instantly after the first visit.
The feature code is imported from draft_features.py, the same file the notebook wrote and used.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from draft_features import DraftFeaturizer, out_of_fold_features
from theme import DIRE, RADIANT, apply_theme

ROOT = Path(__file__).parent
DATA = ROOT / "data"
ART = ROOT / "artifacts"
RANDOM_STATE = 42
CDN = "https://cdn.cloudflare.steamstatic.com"

BRACKETS = {1: "Herald", 2: "Guardian", 3: "Crusader", 4: "Archon",
            5: "Legend", 6: "Ancient", 7: "Divine", 8: "Immortal"}
MIN_RANK_TIER = 30                                   # Crusader and above (notebook section 3.1)
MODEL_BRACKETS = [BRACKETS[i] for i in range(3, 8)]  # brackets the model was trained on
RADIANT_COLOR, DIRE_COLOR = RADIANT, DIRE
MODEL_NAMES = ["Logistic Regression", "Random Forest", "LightGBM"]


# ---------------------------------------------------------------- data
@st.cache_data
def load_heroes():
    h = pd.read_csv(DATA / "heroes.csv")
    h["roles"] = h["roles"].apply(json.loads)
    h["img_url"] = CDN + h["img"].str.rstrip("?")
    h["icon_url"] = CDN + h["icon"].str.rstrip("?")
    return h.sort_values("localized_name").reset_index(drop=True)


@st.cache_data
def load_matches():
    """Raw matches with parsed hero lists and the derived columns used in the notebook."""
    m = pd.read_csv(DATA / "matches_raw.csv")
    for col in ["radiant_team", "dire_team"]:
        m[col] = m[col].apply(lambda s: tuple(sorted(json.loads(s))))
    m["radiant_win"] = m["radiant_win"].astype(int)
    m["duration_min"] = m["duration"] / 60
    m["rank_bracket"] = m["avg_rank_tier"] // 10
    m["bracket"] = m["rank_bracket"].map(BRACKETS)
    return m


def clean_matches(m, min_duration=15.0, min_rank_tier=MIN_RANK_TIER):
    """Same cleaning rules as notebook section 3.1; returns the clean table and a log."""
    valid = set(load_heroes()["id"])
    log = [("Downloaded", len(m))]
    steps = [
        ("Duplicate match IDs", lambda d: ~d["match_id"].duplicated()),
        ("Missing values", lambda d: d[["radiant_win", "avg_rank_tier"]].notna().all(axis=1)),
        ("Invalid draft", lambda d: d.apply(
            lambda r: len(r["radiant_team"]) == 5 and len(r["dire_team"]) == 5
            and len(set(r["radiant_team"] + r["dire_team"])) == 10
            and all(h in valid for h in r["radiant_team"] + r["dire_team"]), axis=1)),
        ("Impossible rank", lambda d: d["avg_rank_tier"].between(10, 80)),
        ("Low-skill brackets (Herald, Guardian)", lambda d: d["avg_rank_tier"] >= min_rank_tier),
        (f"Abandoned (< {min_duration:g} min)", lambda d: d["duration_min"] >= min_duration),
    ]
    for name, rule in steps:
        keep = rule(m)
        log.append((name, int((~keep).sum())))
        m = m[keep]
    log.append(("Remaining", len(m)))
    return m.reset_index(drop=True), pd.DataFrame(log, columns=["step", "matches"])


@st.cache_data
def clean_data(min_duration=15.0, min_rank_tier=MIN_RANK_TIER):
    """Cached clean match table (the cleaning rules take a second on 150k rows)."""
    return clean_matches(load_matches(), min_duration, min_rank_tier)


def split(clean):
    """70 / 15 / 15 stratified split, identical to notebook section 3.4."""
    train, temp = train_test_split(clean, test_size=0.30, stratify=clean["radiant_win"],
                                   random_state=RANDOM_STATE)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["radiant_win"],
                                 random_state=RANDOM_STATE)
    return train, val, test


@st.cache_data(show_spinner="Building features (about 10 seconds the first time)...")
def build_features(min_duration=15.0):
    """Cleaning -> split -> leakage-free features, exactly as in the notebook."""
    heroes = load_heroes()
    clean, _ = clean_data(min_duration)
    train, val, test = split(clean)
    X_train = out_of_fold_features(heroes, train["radiant_team"], train["dire_team"],
                                   train["avg_rank_tier"], train["radiant_win"], seed=RANDOM_STATE)
    f = DraftFeaturizer(heroes).fit(list(train["radiant_team"]), list(train["dire_team"]), train["radiant_win"])
    X_val = f.transform(list(val["radiant_team"]), list(val["dire_team"]), val["avg_rank_tier"])
    X_test = f.transform(list(test["radiant_team"]), list(test["dire_team"]), test["avg_rank_tier"])
    to32 = lambda X: X.astype(np.float32)
    return (to32(X_train), train["radiant_win"].to_numpy(),
            to32(X_val), val["radiant_win"].to_numpy(),
            to32(X_test), test["radiant_win"].to_numpy())


# ---------------------------------------------------------------- model + results
@st.cache_resource
def load_model():
    return joblib.load(ART / "final_model.joblib"), joblib.load(ART / "featurizer.joblib")


@st.cache_data
def load_csv(name, **kwargs):
    return pd.read_csv(ART / name, **kwargs)


@st.cache_data
def hero_stats(match_ids=None):
    """Pick rate and win rate per hero, optionally for a subset of matches."""
    m = clean_data()[0]
    if match_ids is not None:
        m = m[m["match_id"].isin(match_ids)]
    rows = []
    for team, won in (("radiant_team", m["radiant_win"]), ("dire_team", 1 - m["radiant_win"])):
        rows.append(pd.DataFrame({"hero_id": m[team].explode().astype(int).to_numpy(),
                                  "win": np.repeat(won.to_numpy(), 5)}))
    p = pd.concat(rows).groupby("hero_id")["win"].agg(picks="size", win_rate="mean").reset_index()
    p["pick_rate"] = p["picks"] / max(len(m), 1)
    h = load_heroes()[["id", "localized_name", "primary_attr", "attack_type", "roles", "icon_url"]]
    return h.merge(p, left_on="id", right_on="hero_id", how="left").fillna({"picks": 0})


# ---------------------------------------------------------------- UI helpers
def hero_names():
    h = load_heroes()
    return dict(zip(h["id"], h["localized_name"]))


def sidebar_footer():
    st.sidebar.markdown(
        "<div style='margin-top:18px;font-family:Barlow Condensed,sans-serif;letter-spacing:.14em;"
        "text-transform:uppercase;font-weight:800;color:#E8ECF1;font-size:1.1rem'>Echpochmak AI</div>"
        "<div style='font-family:Barlow Condensed,sans-serif;letter-spacing:.12em;text-transform:uppercase;"
        "font-weight:600;font-size:.8rem;color:#F2B44B'>Meta &middot; Counterpicks &middot; Synergy</div>"
        "<div style='color:#8A94A6;font-size:.8rem;margin-top:4px'>Draft analytics concept for the<br>"
        "Uzbekistan Esport Championship</div>", unsafe_allow_html=True)


def page_setup(title, icon=None):
    """Page config, logo and arena theme on every page. `icon` is kept for compatibility and ignored."""
    st.set_page_config(page_title=f"{title} | Echpochmak AI", page_icon=str(ROOT / "assets" / "favicon.png"),
                       layout="wide")
    st.logo(str(ROOT / "assets" / "echpochmak_logo_512.png"), size="large")
    apply_theme()
    sidebar_footer()
