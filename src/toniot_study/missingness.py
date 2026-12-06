"""Missingness injectors. Each returns a boolean mask (n_rows, n_features); True = make NaN.

Scenarios (rate = target fraction of affected cells / rows):
  mcar            every cell independently missing with prob = rate
  mcar:<g>        same, but only the features of group g (e.g. mcar:conn)
  feature:<f>     cells of one feature missing with prob = rate (rate 1.0 = feature lost)
  group:<g>       a fraction `rate` of flows lose every feature of group g (log record lost)
  burst[:<g>]     time-contiguous outages: blocks of `window` consecutive flows (in ts order)
                  lose all features (or group g) until ~rate of flows are affected
  <scenario>~struct
                  silent loss: the same mask, but the cells are written with the value the log uses
                  when it has no record for the flow (Zeek '-' for text fields, the matching numeric
                  code) instead of NaN, so nothing downstream can see that data are missing.
                  Paired with the NaN version (same random mask).
  mnar            numeric features of the primary group (TON_IoT: conn): larger values more likely missing
                  (p = clip(2*rate*rank, 0, 1); mean ~ rate for rate <= 0.5)

Attacker-induced missingness (WP6; make_adv_mask, needs the labels):
  adv:<target>[+bg<b>]
                  rate = attacker budget: the fraction of ATTACK flows whose logged features the
                  attacker suppresses (normal flows untouched). <target> is what disappears:
                    top1 | top3 | top5   the k most important features (audit key features)
                    <group>              every feature of a group (e.g. adv:@primary)
                    rand30               a random 30% of the cells of each manipulated flow
                    all                  every feature (only the flow record itself survives)
                    counts               the packet and byte counters (COUNT_FEATURES): a black-box
                                         attacker who knows no model and no feature ranking
                  +bg<b>: the same target features are also missing in a random fraction b of ALL
                  flows (benign logging failures the attacker can hide among), so "anything missing"
                  is no longer a give-away.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# packet and byte counters per dataset vocabulary (Zeek conn / UNSW-NB15 Argus / CICFlowMeter)
COUNT_FEATURES = ["src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts",
                  "dst_ip_bytes",
                  "sbytes", "dbytes", "spkts", "dpkts",
                  "totalfwdpacket", "totalbwdpackets", "totallengthoffwdpacket", "totallengthofbwdpacket",
                  "subflowfwdpackets", "subflowfwdbytes", "subflowbwdpackets", "subflowbwdbytes"]


def split_struct(name: str) -> tuple[str, bool]:
    """'group:dns~struct' -> ('group:dns', True); 'adv:dns~struct+bg0.1' -> ('adv:dns+bg0.1', True);
    other names -> (name, False)."""
    struct = "~struct" in name
    base = name.replace("~struct", "")
    if "~" in base:
        raise ValueError(f"unknown scenario suffix in {name} (only ~struct)")
    return base, struct


def parse_scenario(name: str) -> tuple[str, str | None]:
    kind, _, arg = name.partition(":")
    return kind, (arg or None)


def make_mask(name: str, rate: float, X: pd.DataFrame, ts: np.ndarray, group_of: dict,
              num_cols: list[str], rng: np.random.Generator, window: int = 200,
              primary_group: str = "conn") -> np.ndarray:
    n, cols = len(X), list(X.columns)
    m = np.zeros((n, len(cols)), dtype=bool)
    if rate <= 0 or n == 0:
        return m
    kind, arg = parse_scenario(name)
    col_idx = {c: i for i, c in enumerate(cols)}

    def group_idx(g):
        idx = [col_idx[c] for c in cols if group_of.get(c) == g]
        if not idx:
            raise ValueError(f"group '{g}' has no features in the dataset")
        return idx

    if kind == "mcar":
        if arg:  # mcar:<group> -> only that group's features (e.g. mcar:conn)
            gi = group_idx(arg)
            m[:, gi] = rng.random((n, len(gi))) < rate
        else:
            m = rng.random((n, len(cols))) < rate
    elif kind == "feature":
        if arg not in col_idx:
            raise ValueError(f"unknown feature {arg}")
        m[:, col_idx[arg]] = rng.random(n) < rate
    elif kind == "group":
        rows = rng.random(n) < rate
        m[np.ix_(rows, group_idx(arg))] = True
    elif kind == "burst":
        target = group_idx(arg) if arg else list(range(len(cols)))
        order = np.argsort(ts, kind="stable")
        n_blocks = max(1, int(np.ceil(n / window)))
        k = min(n_blocks, max(1, int(round(rate * n / window))))
        chosen = rng.choice(n_blocks, size=k, replace=False)
        rows = np.concatenate([order[b * window:(b + 1) * window] for b in chosen])
        m[np.ix_(rows, target)] = True
    elif kind == "mnar":
        conn_num = [c for c in num_cols if group_of.get(c) == primary_group]
        for c in conn_num:
            r = X[c].rank(pct=True, method="average").to_numpy()
            p = np.clip(2 * rate * r, 0, 1)
            m[:, col_idx[c]] = rng.random(n) < p
    else:
        raise ValueError(f"unknown scenario {name}")
    return m


def make_adv_mask(name: str, rate: float, X: pd.DataFrame, y, group_of: dict, key_features: list,
                  rng: np.random.Generator, normal_label: str = "normal"):
    """Attacker-induced mask -> (mask, manipulated_rows). See module docstring."""
    n, cols = len(X), list(X.columns)
    m = np.zeros((n, len(cols)), dtype=bool)
    kind, arg = parse_scenario(name)
    if kind != "adv" or not arg:
        raise ValueError(f"not an adversarial scenario: {name}")
    target, _, bg = arg.partition("+")
    b = float(bg[2:]) if bg.startswith("bg") else 0.0
    col_idx = {c: i for i, c in enumerate(cols)}
    rand_frac = None
    if target in ("top1", "top2", "top3", "top4", "top5"):
        k = int(target[3:])
        feats = [f for f in key_features if f in col_idx][:k]
        if len(feats) < k:
            raise ValueError(f"{target}: only {len(feats)} key features available")
        tgt = [col_idx[f] for f in feats]
    elif target == "all":
        tgt = list(range(len(cols)))
    elif target == "counts":
        tgt = [col_idx[c] for c in COUNT_FEATURES if c in col_idx]
        if not tgt:
            raise ValueError("adv:counts: no packet or byte counters in the dataset")
    elif target.startswith("rand"):
        rand_frac = int(target[4:]) / 100
        tgt = list(range(len(cols)))
    else:
        tgt = [col_idx[c] for c in cols if group_of.get(c) == target]
        if not tgt:
            raise ValueError(f"adv target '{target}' is neither top<k>, all, rand<p> nor a group")
    yv = np.asarray(y).astype(str)
    attack = yv != normal_label
    adv_rows = attack & (rng.random(n) < rate) if rate > 0 else np.zeros(n, bool)
    bg_rows = rng.random(n) < b if b > 0 else np.zeros(n, bool)
    rows = adv_rows | bg_rows
    if rand_frac is None:
        m[np.ix_(rows, tgt)] = True
    else:
        m[rows] = rng.random((int(rows.sum()), len(cols))) < rand_frac
    return m, adv_rows


def apply_mask(X: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    Xm = X.copy()
    for j, c in enumerate(X.columns):
        if mask[:, j].any():
            Xm.loc[mask[:, j], c] = np.nan
    return Xm


def apply_struct(X: pd.DataFrame, mask: np.ndarray, values: dict) -> pd.DataFrame:
    """Silent loss: masked cells get values[col] (the log's 'no record' code), not NaN."""
    Xm = X.copy()
    for j, c in enumerate(X.columns):
        if mask[:, j].any():
            if c not in values:
                raise ValueError(f"no structural value for column {c}")
            Xm.loc[mask[:, j], c] = values[c]
    return Xm
