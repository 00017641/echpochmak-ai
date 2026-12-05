"""The three angles of Echpochmak AI: Meta, Counterpicks and Synergy.

The final model is a logistic regression, so its prediction is a sum of contributions
(log-odds) from every feature. Grouping those contributions gives three angles:

  Meta          what each hero brings on its own     (hero one-hot, strength, role and stat features)
  Counterpicks  hero pairs across the two teams      (counter_score)
  Synergy       hero pairs inside the same team      (synergy features)

Team-composition features (role counts, average stats) are sums over single heroes, so they
belong to Meta; splitting them elsewhere would make the angles overlap.

The skill-level feature is left out: it is the same for both teams.
A log-odds contribution c is shown as win-rate points with the slope of the
sigmoid at 50 %: about 25 * c percentage points.
"""
import numpy as np
import pandas as pd

ANGLES = ["Meta", "Counterpicks", "Synergy"]
POINTS_PER_LOGODDS = 25.0


def angle_of(feature):
    if feature == "avg_rank_tier":
        return None
    if feature == "counter_score":
        return "Counterpicks"
    if "synergy" in feature:
        return "Synergy"
    return "Meta"               # hero one-hot, strength, role counts, average stats


def angle_contributions(model, featurizer, radiant, dire, rank):
    """Win-rate points each angle adds for RADIANT, one row per draft.

    radiant / dire: lists of hero-ID lists (partial drafts allowed); rank: scalar or list."""
    n = len(radiant)
    X = featurizer.transform(radiant, dire, np.broadcast_to(np.asarray(rank, dtype=float), (n,)))
    scaler, lr = model.named_steps["scale"], model.named_steps["model"]
    Xs = pd.DataFrame(scaler.transform(X), columns=scaler.get_feature_names_out())
    contrib = Xs * lr.coef_[0]
    groups = pd.Series([angle_of(c) for c in Xs.columns], index=Xs.columns)
    out = pd.DataFrame({a: contrib.loc[:, groups == a].sum(axis=1) for a in ANGLES})
    return out * POINTS_PER_LOGODDS


def team_angles(model, featurizer, radiant, dire, rank, side):
    """Angle points for one team ("radiant" or "dire") in a single draft."""
    pts = angle_contributions(model, featurizer, [list(radiant)], [list(dire)], rank).iloc[0]
    return pts if side == "radiant" else -pts


def candidate_angles(model, featurizer, side, mine, enemy, rank, candidate_ids):
    """For each candidate hero: how much each angle changes for `side` if it is picked."""
    mine, enemy = list(mine), list(enemy)
    drafts_mine = [mine] + [mine + [int(c)] for c in candidate_ids]
    drafts_enemy = [enemy] * len(drafts_mine)
    radiant, dire = (drafts_mine, drafts_enemy) if side == "radiant" else (drafts_enemy, drafts_mine)
    pts = angle_contributions(model, featurizer, radiant, dire, rank)
    if side == "dire":
        pts = -pts
    delta = pts.iloc[1:].reset_index(drop=True) - pts.iloc[0]
    delta.insert(0, "hero_id", [int(c) for c in candidate_ids])
    return delta
