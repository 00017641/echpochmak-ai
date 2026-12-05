"""Draft Assistant: use the trained model to score drafts and recommend picks.

Written by notebook section 5.1. Kept separate from draft_features.py so that each file is
always written in one piece (the Streamlit app imports both).
"""
import numpy as np
import pandas as pd


def predict_draft(model, featurizer, radiant, dire, rank):
    """Probability that Radiant wins one (possibly partial) draft."""
    X = featurizer.transform([list(radiant)], [list(dire)], [rank])
    return float(model.predict_proba(X)[0, 1])


def recommend_picks(model, featurizer, my_side, my_team, enemy_team, rank, candidates=None):
    """Score every hero still available as the next pick for `my_side` ("radiant" or "dire").

    Returns one row per candidate, best first, with the predicted win probability for my team,
    the gain versus the current draft, and the main reasons (best counter, best partner)."""
    my_team, enemy_team = [int(h) for h in my_team], [int(h) for h in enemy_team]
    # heroes that can still be picked
    taken = set(my_team) | set(enemy_team)
    pool = featurizer.hero_ids if candidates is None else candidates
    cands = [int(h) for h in pool if int(h) not in taken]

    def my_win(mine_list, enemy_list):
        # the model always predicts Radiant, so flip the probability when we are Dire
        radiant, dire = (mine_list, enemy_list) if my_side == "radiant" else (enemy_list, mine_list)
        X = featurizer.transform(radiant, dire, np.full(len(mine_list), rank, dtype=float))
        p = model.predict_proba(X)[:, 1]
        return p if my_side == "radiant" else 1 - p

    current = float(my_win([my_team], [enemy_team])[0])     # win chance before the pick
    win = my_win([my_team + [c] for c in cands], [enemy_team] * len(cands))   # one draft per candidate

    idx = featurizer.index
    name = featurizer.hero_names
    rows = []
    for c, w in zip(cands, win):
        ci = idx[c]
        row = {"hero_id": c, "hero": name[c], "win_prob": w, "gain": w - current,
               "hero_win_rate": featurizer.hero_wr[ci]}
        # explanation: the enemy hero this candidate counters best
        if enemy_team:
            adv = {e: (featurizer.counter[ci, idx[e]] - featurizer.counter[idx[e], ci]) / 2 * 100
                   for e in enemy_team}
            best = max(adv, key=adv.get)
            row["counters"], row["counter_pts"] = name[best], adv[best]
        # explanation: the ally this candidate works best with
        if my_team:
            syn = {a: featurizer.synergy[ci, idx[a]] * 100 for a in my_team}
            best = max(syn, key=syn.get)
            row["combos_with"], row["synergy_pts"] = name[best], syn[best]
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("win_prob", ascending=False).reset_index(drop=True)
    out.attrs["current_win_prob"] = current
    return out
