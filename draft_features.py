"""Draft feature engineering for the Dota 2 draft assistant.

This file is written by the notebook (section 3.5) so that the Streamlit app imports
exactly the same feature code that the models were trained with.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROLES = ["Carry", "Support", "Initiator", "Disabler", "Nuker", "Durable", "Escape", "Pusher"]
STATS = ["move_speed", "base_armor", "base_str", "base_agi", "base_int"]
PAIRS = list(combinations(range(5), 2))   # the 10 hero pairs inside a team of 5


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class DraftFeaturizer:
    """Learns hero, counter and synergy statistics from training matches and turns
    a (possibly partial) draft into model features, always from Radiant's point of view."""

    def __init__(self, heroes, m_hero=20.0, m_pair=30.0):
        self.hero_ids = heroes["id"].astype(int).to_numpy()
        self.hero_names = dict(zip(self.hero_ids, heroes["localized_name"]))
        self.index = {h: i for i, h in enumerate(self.hero_ids)}
        self.n = len(self.hero_ids)
        self.m_hero, self.m_pair = m_hero, m_pair   # smoothing strength (pseudo-games)

        # Static hero attributes from the hero table (no match results involved)
        self.attrs = {"melee": heroes["attack_type"].eq("Melee").to_numpy(float)}
        for role in ROLES:
            self.attrs[role.lower()] = heroes["roles"].apply(lambda r, role=role: role in r).to_numpy(float)
        for stat in STATS:
            self.attrs[stat] = heroes[stat].to_numpy(float)

    # ---------- helpers ----------
    def _to_idx(self, teams):
        """Hero-ID lists (0-5 heroes each) -> (n_matches, 5) array of hero positions, -1 = empty slot.

        Unknown hero IDs (e.g. a hero added in a later patch) are skipped instead of crashing;
        more than 5 heroes in a team, or the same hero twice, is rejected with a clear error."""
        out = np.full((len(teams), 5), -1, dtype=int)
        for row, team in enumerate(teams):
            known = [self.index[int(h)] for h in team if int(h) in self.index]
            if len(known) > 5 or len(set(known)) != len(known):
                raise ValueError(f"Invalid team in row {row}: {list(team)}")
            out[row, :len(known)] = known
        return out

    def _pair_counts(self, a, b, y):
        """Count games and wins for every (hero a, hero b) pair; y = 1 when hero a's side won."""
        # Turn every (hero a, hero b) pair into a single number so bincount can count all pairs at once
        flat = a.ravel() * self.n + b.ravel()
        games = np.bincount(flat, minlength=self.n ** 2).reshape(self.n, self.n)
        wins = np.bincount(flat, weights=y.ravel(), minlength=self.n ** 2).reshape(self.n, self.n)
        return games, wins

    # ---------- learning from training matches ----------
    def fit(self, radiant, dire, y):
        R, D = self._to_idx(radiant), self._to_idx(dire)
        assert (R >= 0).all() and (D >= 0).all(), "fit() needs complete 5v5 drafts"
        y = np.asarray(y, dtype=float)

        # 1) Individual hero win rate, smoothed towards 50 %
        # every pick, and whether that hero's team won
        picks = np.concatenate([R.ravel(), D.ravel()])
        won = np.concatenate([np.repeat(y, 5), np.repeat(1 - y, 5)])
        self.hero_games = np.bincount(picks, minlength=self.n).astype(float)
        hero_wins = np.bincount(picks, weights=won, minlength=self.n)
        self.hero_wr = (hero_wins + 0.5 * self.m_hero) / (self.hero_games + self.m_hero)
        strength = logit(self.hero_wr)

        # 2) Counter matrix: hero i (row) playing AGAINST hero j (column)
        a = np.broadcast_to(R[:, :, None], (len(R), 5, 5))
        b = np.broadcast_to(D[:, None, :], (len(R), 5, 5))
        yy = np.broadcast_to(y[:, None, None], (len(R), 5, 5))
        g1, w1 = self._pair_counts(a, b, yy)          # Radiant hero vs Dire hero
        g2, w2 = self._pair_counts(b, a, 1 - yy)      # Dire hero vs Radiant hero
        self.vs_games, vs_wins = g1 + g2, w1 + w2
        # Expected win rate if only individual strength mattered, then keep the EXTRA effect
        expected = sigmoid(strength[:, None] - strength[None, :])
        self.counter = (vs_wins - self.vs_games * expected) / (self.vs_games + self.m_pair)

        # 3) Synergy matrix: heroes i and j on the SAME team
        games = np.zeros((self.n, self.n))
        wins = np.zeros((self.n, self.n))
        for team, yt in ((R, y), (D, 1 - y)):
            for i, j in PAIRS:
                for p, q in ((team[:, i], team[:, j]), (team[:, j], team[:, i])):
                    g, w = self._pair_counts(p, q, yt)
                    games += g
                    wins += w
        self.with_games = games
        expected = sigmoid(strength[:, None] + strength[None, :])
        self.synergy = (wins - games * expected) / (games + self.m_pair)
        np.fill_diagonal(self.synergy, 0.0)
        return self

    # ---------- turning drafts into features ----------
    def transform(self, radiant, dire, rank):
        R, D = self._to_idx(radiant), self._to_idx(dire)
        n_rows = len(R)
        mR, mD = R >= 0, D >= 0
        Rs, Ds = np.where(mR, R, 0), np.where(mD, D, 0)
        feats = {}

        # One-hot draft: +1 hero on Radiant, -1 hero on Dire, 0 not picked
        onehot = np.zeros((n_rows, self.n))
        for k in range(5):
            rows = np.flatnonzero(mR[:, k]); onehot[rows, R[rows, k]] += 1
            rows = np.flatnonzero(mD[:, k]); onehot[rows, D[rows, k]] -= 1

        # Individual strength (sum of log-odds of the smoothed win rates)
        strength = logit(self.hero_wr)        # log-odds, so strengths can simply be added up
        feats["radiant_strength"] = (strength[Rs] * mR).sum(1)
        feats["dire_strength"] = (strength[Ds] * mD).sum(1)
        feats["diff_strength"] = feats["radiant_strength"] - feats["dire_strength"]

        # Counter score: how much Radiant's heroes counter Dire's, minus the reverse
        both = mR[:, :, None] & mD[:, None, :]   # only count pairs where both heroes are known
        rc = self.counter[Rs[:, :, None], Ds[:, None, :]]
        dc = self.counter[Ds[:, None, :], Rs[:, :, None]]
        feats["counter_score"] = ((rc - dc) / 2 * both).sum((1, 2))

        # Synergy: sum over the hero pairs inside each team
        for side, T, M in (("radiant", Rs, mR), ("dire", Ds, mD)):
            feats[f"{side}_synergy"] = sum(self.synergy[T[:, i], T[:, j]] * (M[:, i] & M[:, j])
                                           for i, j in PAIRS)
        feats["diff_synergy"] = feats["radiant_synergy"] - feats["dire_synergy"]

        # Team composition: role counts and average base stats, Radiant minus Dire.
        # For partial drafts the values are shrunk by draft progress (fewest picks on either side / 5):
        # an average over 1-2 heroes is far more extreme than over 5, and the model learned its weights
        # on complete teams. For complete 5v5 drafts the weight is 1, so training features are unchanged.
        n_r, n_d = mR.sum(1), mD.sum(1)
        progress = np.minimum(n_r, n_d) / 5
        for name, values in self.attrs.items():
            avg_r = (values[Rs] * mR).sum(1) / np.maximum(n_r, 1)
            avg_d = (values[Ds] * mD).sum(1) / np.maximum(n_d, 1)
            if name in STATS:
                feats[f"diff_avg_{name}"] = (avg_r - avg_d) * progress
            else:   # role count difference = share difference x 5 heroes
                feats[f"diff_n_{name}"] = (avg_r - avg_d) * 5 * progress

        feats["avg_rank_tier"] = np.broadcast_to(np.asarray(rank, dtype=float), (n_rows,))

        # engineered features first, then the 127 hero columns
        dense = pd.DataFrame(feats)
        hot = pd.DataFrame(onehot, columns=[f"hero_{h}" for h in self.hero_ids])
        return pd.concat([dense, hot], axis=1)


def out_of_fold_features(heroes, radiant, dire, rank, y, n_splits=5, seed=42, **kwargs):
    """Training-set features where each match's statistics come from the OTHER folds only,
    so a match's own result never leaks into its own features."""
    radiant, dire = np.asarray(list(radiant)), np.asarray(list(dire))
    rank, y = np.asarray(rank), np.asarray(y)
    parts = []
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, out_idx in folds.split(radiant, y):
        # learn the statistics on 4 folds and use them to build features for the 5th
        f = DraftFeaturizer(heroes, **kwargs).fit(radiant[fit_idx], dire[fit_idx], y[fit_idx])
        part = f.transform(radiant[out_idx], dire[out_idx], rank[out_idx])
        part.index = out_idx
        parts.append(part)
    return pd.concat(parts).sort_index()
