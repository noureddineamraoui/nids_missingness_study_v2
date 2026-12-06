"""Experiment runner: missingness scenario x rate x recovery strategy x model x seed.

inject="test" : model trained on clean data, missingness only at deployment (test).
                Models are cached and reused, so this mode is cheap.
inject="both" : same mechanism applied to train and test; model retrained per run.
inject="train@<r>" : training data gets the same scenario at a FIXED rate r (e.g. train@0.3),
                test rate varies -> robustness when train and deployment rates differ.
                One model per (scenario, strategy, model, seed), cached across test rates.

Results are appended to results.csv (resumable: finished runs are skipped).
"""
from __future__ import annotations

import json
import re
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, recall_score

from .features import KEY_FEATURES, LABEL, TARGET
from .missingness import apply_mask, apply_struct, make_adv_mask, make_mask, split_struct
from .recovery import STRATEGIES, Encoder, Imputer, parse_strategy
from .strong_imputers import STRONG
from .models import MODELS, make_model as _make_model
from .gpu import device_info, resolve_device

SK_NATIVE_TREES = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 4)

PRESETS = {
    "quick": dict(models=["dt", "hgb"], seeds=[0], rates=[0.0, 0.2, 0.4, 0.6],
                  scenarios=["mcar", "group:@primary", "burst", "mnar", "feature:@k1"],
                  strategies=["median", "hotdeck", "indicator", "locf", "native", "drop_retrain"],
                  inject=["test"]),
    "main": dict(models=["dt", "rf", "hgb"], seeds=[0, 1, 2],
                 rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                 scenarios=["mcar", "mnar", "group:@primary", "group:@second", "burst", "burst:@primary",
                            "feature:@k1", "feature:@k2", "feature:@k3", "feature:@k4", "feature:@k5"],
                 strategies=STRATEGIES, inject=["test"]),
    "train_missing": dict(models=["dt", "hgb"], seeds=[0, 1, 2], rates=[0.0, 0.2, 0.4, 0.6],
                          scenarios=["mcar", "group:@primary", "burst"],
                          strategies=["median", "hotdeck", "indicator", "knn", "locf", "native"],
                          inject=["both"]),
}
PRESETS.update({
    # Check 1: MCAR restricted to conn features (structural dns/ssl/http fields untouched)
    "sens_conn_mcar": dict(models=["dt", "rf", "hgb"], seeds=[0, 1, 2],
                           rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], scenarios=["mcar:@primary"],
                           strategies=STRATEGIES, inject=["test"]),
    # Check 2: KNN reference-set size
    "sens_knn_ref": dict(models=["dt", "hgb"], seeds=[0],
                         rates=[0.0, 0.2, 0.4, 0.6],
                         scenarios=["mcar", "mcar:@primary", "mnar", "feature:@k4"],
                         strategies=["knn_500", "knn_2000", "knn_8000"], inject=["test"],
                         feature_full_loss=True),
    # Check 3: train at a fixed 30% missing rate, test at 0-60%
    "sens_mismatch": dict(models=["dt", "hgb"], seeds=[0, 1, 2],
                          rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                          scenarios=["mcar", "mcar:@primary", "group:@primary"],
                          strategies=["median", "hotdeck", "indicator", "knn", "native"],
                          inject=["train@0.3"]),
})


PRESETS.update({
    # GPU models (XGBoost device=cuda, PyTorch MLP) on the main grid
    "main_gpu": dict(PRESETS["main"], models=["xgb", "mlp"]),
    # WP4: strong model-based imputers vs the best simple ones (median, knn) on the scenarios
    # where something is left in the row to impute from (bursts lose whole rows -> excluded)
    "strong": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0, 1, 2],
                   rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   scenarios=["mcar", "mnar", "group:@primary", "group:@second", "burst:@primary",
                              "feature:@k1", "feature:@k2", "feature:@k3"],
                   strategies=["median", "knn"] + STRONG, inject=["test"]),
    "strong_quick": dict(models=["dt", "hgb"], seeds=[0], rates=[0.0, 0.2, 0.4, 0.6],
                         scenarios=["mcar", "group:@primary", "feature:@k1"],
                         strategies=["median", "knn"] + STRONG, inject=["test"]),
    # WP6: attacker-induced missingness. rate = attacker budget (fraction of attack flows whose
    # logged features are suppressed); +bg0.1 = the same features also fail in 10% of all flows
    "adv": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0, 1, 2],
                rates=[0.0, 0.25, 0.5, 0.75, 1.0],
                scenarios=["adv:top1", "adv:top3", "adv:top5", "adv:@primary", "adv:all", "adv:rand30",
                           "adv:top3+bg0.1", "adv:@primary+bg0.1"],
                strategies=["median", "knn", "missforest", "dae", "indicator", "native"],
                inject=["test"], feature_full_loss=False),
    "adv_quick": dict(models=["dt", "hgb"], seeds=[0], rates=[0.0, 0.5, 1.0],
                      scenarios=["adv:top3", "adv:@primary+bg0.1"],
                      strategies=["median", "knn", "indicator", "native"], inject=["test"],
                      feature_full_loss=False),
    # WP6 defences: (a) training with benign-style MCAR missingness (the defender does not know the
    # attack), (b) training with the attacker's own pattern at budget 50% (defender anticipates it)
    "adv_defence": dict(models=["dt", "hgb", "xgb"], seeds=[0, 1, 2],
                        rates=[0.0, 0.25, 0.5, 0.75, 1.0],
                        scenarios=["adv:top3", "adv:@primary", "adv:all", "adv:top3+bg0.1",
                                   "adv:@primary+bg0.1"],
                        strategies=["median", "missforest", "dae", "indicator", "native"],
                        inject=["train@0.3/rows0.5/mcar", "train@0.5"], feature_full_loss=False),
    # WP7 gap: clean macro-F1 on the random split for every model and seed (compare with exp_strong
    # rate 0 on the chronological split -> random-split inflation)
    "random_clean": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0, 1, 2], rates=[0.0],
                         scenarios=["mcar"], strategies=["median"], inject=["test"], split="random"),
    # WP4b-1: imputer selection by masked validation (validation split only; no test data)
    "select": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0], eval_on="val",
                   rates=[0.2, 0.4, 0.6],
                   scenarios=["mcar", "mnar", "group:@primary", "group:@second", "burst:@primary",
                              "feature:@k1", "feature:@k2", "feature:@k3"],
                   strategies=["median", "knn"] + STRONG, inject=["test"]),
    # WP4b-2: train@0.3 with only half of the training rows masked (complete rows kept)
    "strong_train30_rows": dict(models=["dt", "hgb", "xgb"], seeds=[0, 1, 2],
                                rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                                scenarios=["mcar", "group:@primary"],
                                strategies=["median", "knn", "missforest", "dae"],
                                inject=["train@0.3/rows0.5"]),
    # WP4: the same imputers when the training data also has 30% missing cells
    "strong_train30": dict(models=["dt", "hgb", "xgb"], seeds=[0, 1, 2],
                           rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                           scenarios=["mcar", "group:@primary"],
                           strategies=["median", "knn"] + STRONG, inject=["train@0.3"]),
    "quick_gpu": dict(PRESETS["quick"], models=["xgb", "mlp"]),
    # Major revision R1: silent (structural-code) vs visible (NaN) loss of application-layer logs.
    # Same random masks for both versions (the ~struct suffix does not change the seed).
    "silent": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0, 1, 2],
                   rates=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   scenarios=["group:dns", "group:dns~struct", "group:http", "group:http~struct",
                              "group:ssl", "group:ssl~struct"],
                   strategies=["median", "knn", "missforest", "indicator", "native"], inject=["test"]),
    # R2: weaker attackers. Capability (i): app-layer fields of the attacker's own hosts; black box:
    # packet and byte counters only (no model or ranking knowledge). With and without benign cover.
    "adv_weak": dict(models=["dt", "rf", "hgb", "xgb", "mlp"], seeds=[0, 1, 2],
                     rates=[0.0, 0.25, 0.5, 0.75, 1.0],
                     scenarios=["adv:counts", "adv:counts+bg0.1"],
                     strategies=["median", "knn", "missforest", "dae", "indicator", "native"],
                     inject=["test"], feature_full_loss=False),
    # R3: the 15% all-row training regime as a defence (does a moderate share defend like half-row?)
    "adv_defence15": dict(models=["dt", "hgb", "xgb"], seeds=[0, 1, 2],
                          rates=[0.0, 0.25, 0.5, 0.75, 1.0],
                          scenarios=["adv:top3", "adv:@primary", "adv:all", "adv:top3+bg0.1",
                                     "adv:@primary+bg0.1"],
                          strategies=["median", "missforest", "dae", "indicator", "native"],
                          inject=["train@0.15/mcar"], feature_full_loss=False),
})


def parse_inject(name: str) -> tuple[str, float | None]:
    if name in ("test", "both"):
        return name, None
    m = re.fullmatch(r"train@([0-9.]+)(/rows[0-9.]+)?(/[A-Za-z@:+0-9._]+)?", name)
    if not m:
        raise ValueError(f"inject must be test | both | train@<rate>[/rows<frac>][/<scenario>], got {name!r}")
    return "train_fixed", float(m.group(1))


def inject_train_scenario(name: str) -> str | None:
    """train@0.3/rows0.5/mcar -> 'mcar': the training mask uses this scenario instead of the test
    scenario (e.g. benign-style MCAR in training, attacker-induced missingness at test time)."""
    parts = name.split("/")
    rest = [p for p in parts[1:] if not p.startswith("rows")]
    return rest[0] if rest else None


def inject_rows(name: str) -> float | None:
    """train@0.3/rows0.5 -> 0.5: only this fraction of training rows receives missing cells,
    the rest stay complete (so the model also sees fully observed rows)."""
    m = re.search(r"/rows([0-9.]+)(/|$)", name)
    return float(m.group(1)) if m else None


KEY = ["split", "inject", "model", "seed", "scenario", "rate", "strategy"]


@dataclass
class ExpConfig:
    dataset: str
    out_dir: str
    split: str = "chrono"                 # chrono | random | global (one time cut for all classes)
    eval_on: str = "test"                 # test | val
    models: list = field(default_factory=lambda: ["dt", "hgb"])
    seeds: list = field(default_factory=lambda: [0])
    rates: list = field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6])
    scenarios: list = field(default_factory=lambda: ["mcar"])
    strategies: list = field(default_factory=lambda: ["median"])
    inject: list = field(default_factory=lambda: ["test"])
    feature_full_loss: bool = True        # add rate 1.0 for feature:* scenarios
    max_train: int = 0                    # 0 = all train rows
    knn_ref: int = 2000
    burst_window: int = 200
    class_weight: str | None = "balanced"
    drop_threshold: float = 0.5
    min_eval_rows_major: int = 500       # classes with fewer eval rows are left out of macro_f1_major
    device: str = "auto"                 # auto | cuda | cpu  (xgb, mlp, torch KNN)
    knn_backend: str = "auto"            # auto (torch on CUDA, else sklearn) | torch | sklearn
    strong_fit_rows: int = 20000         # training rows used to fit mice / missforest (dae: >= 50k)
    save_preds: bool = False             # write per-flow predictions (preds/*.npz) for window analysis

    @classmethod
    def from_preset(cls, name, **kw):
        d = dict(PRESETS[name]); d.update({k: v for k, v in kw.items() if v is not None})
        return cls(**d)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def native_ok(model: str) -> bool:
    return model in ("hgb", "xgb") or (SK_NATIVE_TREES and model in ("dt", "rf"))


def metrics(y_true: pd.Series, y_pred: np.ndarray, classes: list[str],
            major: list[str] | None = None) -> dict:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    bt, bp = (yt != "normal").astype(int), (yp != "normal").astype(int)
    pc = f1_score(yt, yp, labels=classes, average=None, zero_division=0)
    normal = bt == 0
    maj = major or classes
    return {"macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
            "macro_f1_major": f1_score(yt, yp, labels=maj, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, yp, average="weighted", zero_division=0),
            "accuracy": accuracy_score(yt, yp),
            "binary_f1": f1_score(bt, bp, zero_division=0),
            "attack_recall": recall_score(bt, bp, zero_division=0),
            "normal_fpr": float(bp[normal].mean()) if normal.any() else np.nan,
            "per_class_f1": json.dumps({c: round(float(v), 4) for c, v in zip(classes, pc)})}


def _rng(seed, scenario, rate, part):
    return np.random.default_rng([seed, zlib.crc32(scenario.encode()), int(round(rate * 1000)), part])


class Runner:
    def __init__(self, cfg: ExpConfig):
        self.cfg = cfg
        self.out = Path(cfg.out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.res_path = self.out / "results.csv"
        self._load()
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self.cache: dict = {}
        self.done = set()
        if self.res_path.exists():
            prev = pd.read_csv(self.res_path)
            self.done = set(map(tuple, prev[KEY].astype(str).to_numpy()))
            log(f"Resuming: {len(self.done)} runs already in {self.res_path.name}")
        self.buffer: list[dict] = []
        self._train_mask_key, self._train_mask = None, None
        # imputers are model-independent: fit once per training mask, impute the test set once per
        # (seed, scenario, rate) and reuse for every model (matters for mice / missforest / dae)
        self.imp_cache: dict = {}
        self._imp_gen = None
        self.te_cache: dict = {}
        self._te_gen = None
        for s_ in cfg.strategies:
            parse_strategy(s_)
        for i_ in cfg.inject:
            parse_inject(i_)

    def _load(self):
        c = self.cfg
        df = pd.read_parquet(c.dataset)
        meta = json.loads(Path(c.dataset).with_suffix(".meta.json").read_text())
        self.num, self.cat = meta["numeric_features"], meta["categorical_features"]
        self.group_of = meta["group_of"]
        # placeholders: @primary / @second group, @k1..@kN key features (old TON_IoT metadata -> defaults)
        self.primary = meta.get("primary_group") or "conn"
        self.second = meta.get("second_group") or ("dns" if self.primary == "conn" else self.primary)
        self.key = meta.get("key_features") or KEY_FEATURES
        resolved = [self._resolve(x) for x in c.scenarios]
        if resolved != list(c.scenarios):
            log(f"Scenarios resolved: {dict(zip(c.scenarios, resolved))}")
        c.scenarios = list(dict.fromkeys(resolved))
        sc = f"split_{c.split}"
        if c.split == "global" and sc not in df:
            # one time cut for all classes: earliest 70% of flows train, next 15% val, latest 15% test
            order = df.sort_values("ts", kind="stable").index
            n = len(order); a, b = int(round(0.70 * n)), int(round(0.85 * n))
            df[sc] = "train"
            df.loc[order[a:b], sc] = "val"
            df.loc[order[b:], sc] = "test"
            missing = set(df[TARGET].unique()) - set(df.loc[df[sc] == c.eval_on, TARGET].unique())
            if missing:
                log(f"WARNING: global split leaves these classes out of '{c.eval_on}': {sorted(missing)}")
        tr, te = df[df[sc] == "train"], df[df[sc] == c.eval_on]
        if c.max_train and len(tr) > c.max_train:
            frac = c.max_train / len(tr)
            sh = tr.sample(frac=1.0, random_state=0)
            quota = (sh[TARGET].map(sh[TARGET].value_counts()).astype(float) * frac).round().clip(lower=1)
            tr = sh[sh.groupby(TARGET, observed=True).cumcount() < quota].sort_index()
        self.enc = Encoder(self.num, self.cat).fit(tr)
        self.Xtr, self.Xte = self.enc.transform(tr), self.enc.transform(te)
        self.ytr, self.yte = tr[TARGET].astype(str), te[TARGET].astype(str)
        self.ts_tr, self.ts_te = tr["ts"].to_numpy(), te["ts"].to_numpy()
        self.classes = sorted(self.ytr.unique())
        vc = self.yte.value_counts()
        self.major = [k for k in self.classes if vc.get(k, 0) >= c.min_eval_rows_major]
        o = np.argsort(self.ts_te, kind="stable")
        yo = self.yte.to_numpy()[o]
        same_prev = float((yo[1:] == yo[:-1]).mean()) if len(yo) > 1 else np.nan
        diag = {"split": c.split, "eval_on": c.eval_on, "n_train": len(tr), "n_eval": len(te),
                "eval_pct_flows_whose_previous_flow_has_same_class": round(100 * same_prev, 2),
                "eval_class_counts": self.yte.value_counts().to_dict(),
                "major_classes_for_macro_f1_major": self.major,
                "device": device_info(), "device_used": resolve_device(c.device),
                "knn_backend": (c.knn_backend if c.knn_backend != "auto"
                                else ("torch" if device_info()["cuda"] else "sklearn"))}
        (self.out / "diagnostics.json").write_text(json.dumps(diag, indent=2))
        di = device_info()
        log(f"Device: {'CUDA GPU ' + di.get('gpu_name', '') if di['cuda'] else 'CPU only'} | "
            f"GPU used for: torch KNN, xgb, mlp; dt/rf/hgb always CPU (scikit-learn)")
        for m_ in c.models:
            if m_ not in MODELS:
                raise ValueError(f"unknown model {m_}; available: {MODELS}")
        log(f"Temporal class clustering in eval set: {100 * same_prev:.1f}% of flows have a same-class "
            f"predecessor (high -> LOCF results are optimistic)")
        log(f"Data: train {len(tr):,}, {c.eval_on} {len(te):,}, {len(self.enc.columns)} features, "
            f"{len(self.classes)} classes, split={c.split}")

    def _resolve(self, scen: str) -> str:
        def rep(tok):
            if tok == "@primary":
                return self.primary
            if tok == "@second":
                return self.second
            if re.fullmatch(r"@k\d+", tok):
                i = int(tok[2:]) - 1
                if i >= len(self.key):
                    raise ValueError(f"{tok}: only {len(self.key)} key features in metadata")
                return self.key[i]
            return tok
        scen, struct = split_struct(scen)
        sfx = "~struct" if struct else ""
        kind, _, arg = scen.partition(":")
        if not arg:
            return kind + sfx
        tgt, plus, extra = arg.partition("+")  # adv:@primary+bg0.1
        return f"{kind}:{rep(tgt)}{plus}{extra}{sfx}"

    # ------------------------------------------------------------------
    def _fit(self, model, seed, Xtr_t, ytr, key=None):
        if key is not None and key in self.cache:
            return self.cache[key], 0.0
        t0 = time.time()
        m = _make_model(model, seed, self.cfg.class_weight, self.cfg.device,
                        cat_cols=[c for c in Xtr_t.columns if c in set(self.cat)]).fit(Xtr_t, ytr)
        dt = time.time() - t0
        if key is not None:
            self.cache[key] = m
        return m, dt

    def _adv_metrics(self, pred, mte) -> dict:
        """Evasion on the attacker-manipulated flows + a 'missingness alarm' baseline.
        adv_evasion_pct     manipulated attack flows predicted 'normal' (%)
        adv_correct_pct     manipulated attack flows given their true class (%)
        alarm_*             model OR 'flag every flow with a missing cell' (binary attack recall /
                            normal FPR): what a log-gap alert adds on top of the model"""
        yt = np.asarray(self.yte).astype(str)
        p = np.asarray(pred).astype(str)
        out = {"adv_n_manipulated": 0, "adv_evasion_pct": np.nan, "adv_correct_pct": np.nan}
        rows = getattr(self, "_adv_rows", None)
        if rows is not None and rows.any():
            out["adv_n_manipulated"] = int(rows.sum())
            out["adv_evasion_pct"] = round(100 * float(np.mean(p[rows] == "normal")), 3)
            out["adv_correct_pct"] = round(100 * float(np.mean(p[rows] == yt[rows])), 3)
        flag = mte.any(axis=1) | (p != "normal")
        att = yt != "normal"
        out["alarm_attack_recall"] = round(float(flag[att].mean()), 5) if att.any() else np.nan
        out["alarm_normal_fpr"] = round(float(flag[~att].mean()), 5) if (~att).any() else np.nan
        return out

    def _struct_values(self) -> dict:
        """Per column, the value the log writes when it has no record for the flow: the most common
        encoded value among training flows where every text field of the column's group is '-'
        (Zeek's 'no record'); columns of groups without text fields: the training mode."""
        if getattr(self, "_struct_vals", None) is None:
            X, vals = self.Xtr, {}
            groups = {}
            for col in X.columns:
                groups.setdefault(self.group_of.get(col), []).append(col)
            for g, cols in groups.items():
                cat = [col for col in cols if col in self.cat and "-" in self.enc.maps.get(col, {})]
                absent = np.ones(len(X), bool)
                for col in cat:
                    absent &= (X[col].to_numpy() == self.enc.maps[col]["-"])
                if not cat or absent.sum() < 50:
                    absent = np.ones(len(X), bool)
                for col in cols:
                    v = X.loc[absent, col].dropna()
                    vals[col] = float(v.mode().iloc[0]) if len(v) else 0.0
            self._struct_vals = vals
            log("Structural ('no record') values: " + ", ".join(f"{k}={v:g}" for k, v in vals.items()
                                                                if self.group_of.get(k) != self.primary))
        return self._struct_vals

    def _apply(self, scen, X, mask):
        """NaN for visible loss; the log's 'no record' value for silent loss (~struct)."""
        if split_struct(scen)[1]:
            return apply_struct(X, mask, self._struct_values())
        return apply_mask(X, mask)

    def _mask(self, scen, rate, X, ts, y, rng):
        """-> (mask, manipulated attack rows or None)."""
        scen = split_struct(scen)[0]
        if scen.startswith("adv:"):
            return make_adv_mask(scen, rate, X, y, self.group_of, self.key, rng)
        return make_mask(scen, rate, X, ts, self.group_of, self.num, rng, self.cfg.burst_window,
                         self.primary), None

    def _imp_error(self, Xt, cols, mte) -> dict:
        """Error of the imputed values on the masked cells (true values known):
        imp_nrmse   RMSE of signed-log values, each feature scaled by its training std (numeric)
        imp_cat_acc share of masked categorical cells restored to the true code."""
        out = {"imp_nrmse": np.nan, "imp_cat_acc": np.nan}
        try:
            if not hasattr(Xt, "columns") or any(col not in Xt.columns for col in cols):
                return out
            if not hasattr(self, "_sl_sd"):
                y = self.Xtr.astype("float64")
                y = np.sign(y) * np.log1p(np.abs(y))
                sd = y.std(axis=0)
                self._sl_sd = sd.where(sd > 0, 1.0)
            allc = list(self.enc.columns)
            idx = [allc.index(col) for col in cols]
            M = mte[:, idx]
            if not M.any():
                return out
            true = self.Xte[cols].to_numpy("float64")
            imp = Xt[cols].to_numpy("float64")
            iscat = np.array([col in self.cat for col in cols])
            num = M & ~iscat[None, :]
            if num.any():
                f = lambda a: np.sign(a) * np.log1p(np.abs(a))  # noqa: E731
                d = (f(imp) - f(true)) / self._sl_sd[cols].to_numpy()[None, :]
                v = d[num]
                v = v[~np.isnan(v)]
                if len(v):
                    out["imp_nrmse"] = round(float(np.sqrt(np.mean(v ** 2))), 4)
            cm = M & iscat[None, :]
            if cm.any():
                ok = imp[cm] == true[cm]
                out["imp_cat_acc"] = round(float(np.mean(ok)), 4)
        except Exception:  # never let a diagnostic break a run
            pass
        return out

    def _imputer(self, strat, cols, seed, train_key, Xtr_m):
        """Fitted imputer (cached per training mask) + lazily imputed training matrix."""
        c = self.cfg
        if self._imp_gen != train_key:
            self.imp_cache, self._imp_gen = {}, train_key
        k = (strat, tuple(cols))
        if k not in self.imp_cache:
            t0 = time.time()
            imp = Imputer(strat, [x for x in self.cat if x in cols], c.knn_ref, seed,
                          c.knn_backend, c.device, c.strong_fit_rows).fit(Xtr_m[cols])
            fit_t = time.time() - t0
            box = {}

            def xtr_t(imp=imp, box=box):
                if "v" not in box:
                    box["v"] = imp.transform(Xtr_m[cols], self.ts_tr)
                return box["v"]
            self.imp_cache[k] = (imp, fit_t, {"Xtr_t": xtr_t})
        return self.imp_cache[k]

    def _record(self, rec):
        self.buffer.append(rec)
        self.done.add(tuple(str(rec[k]) for k in KEY))
        if len(self.buffer) >= 25:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        df = pd.DataFrame(self.buffer)
        if self.res_path.exists():
            header = pd.read_csv(self.res_path, nrows=0).columns.tolist()
            extra = [c for c in df.columns if c not in header]
            if extra:
                log(f"WARNING: columns {extra} not in existing results.csv header; not stored")
            df = df.reindex(columns=header)
            df.to_csv(self.res_path, mode="a", index=False, header=False)
        else:
            df.to_csv(self.res_path, index=False)
        self.buffer = []

    def _rates(self, scenario):
        r = list(self.cfg.rates)
        if scenario.startswith("feature:") and self.cfg.feature_full_loss and 1.0 not in r:
            r.append(1.0)
        return r

    # ------------------------------------------------------------------
    def run(self):
        c = self.cfg
        n_total = sum(len(self._rates(s)) for s in c.scenarios) * len(c.strategies) * \
            len(c.models) * len(c.seeds) * len(c.inject)
        log(f"Planned runs: {n_total} (some may be skipped: done / not applicable)")
        t_start, n_done = time.time(), 0
        for inject in c.inject:
            for seed in c.seeds:
                for scen in c.scenarios:
                    for rate in self._rates(scen):
                        base = split_struct(scen)[0]  # same mask for the NaN and ~struct versions
                        mte, self._adv_rows = self._mask(scen, rate, self.Xte, self.ts_te, self.yte,
                                                         _rng(seed, base, rate, 1))
                        Xte_m = self._apply(scen, self.Xte, mte)
                        mode, r_train = parse_inject(inject)
                        if mode == "both":
                            mtr, _ = self._mask(scen, rate, self.Xtr, self.ts_tr, self.ytr,
                                                _rng(seed, base, rate, 0))
                            Xtr_m = self._apply(scen, self.Xtr, mtr)
                        elif mode == "train_fixed":
                            scen_tr = self._resolve(inject_train_scenario(inject) or scen)
                            tk = (inject, seed, scen_tr, r_train)
                            if self._train_mask_key != tk:
                                mtr, _ = self._mask(scen_tr, r_train, self.Xtr, self.ts_tr, self.ytr,
                                                    _rng(seed, split_struct(scen_tr)[0], r_train, 0))
                                rows = inject_rows(inject)
                                if rows is not None:
                                    keep = _rng(seed, scen_tr, r_train, 2).random(len(mtr)) < rows
                                    mtr = mtr & keep[:, None]
                                self._train_mask = (mtr, self._apply(scen_tr, self.Xtr, mtr))
                                self._train_mask_key = tk
                            mtr, Xtr_m = self._train_mask
                        else:
                            mtr, Xtr_m = None, self.Xtr
                        for model in c.models:
                            for strat in c.strategies:
                                key = (c.split, inject, model, str(seed), scen, str(rate), strat)
                                if key in self.done:
                                    continue
                                if strat == "native" and not native_ok(model):
                                    continue
                                rec = self._one(inject, seed, scen, rate, model, strat,
                                                Xtr_m, Xte_m, mte, mtr)
                                self._record(rec)
                                n_done += 1
                        log(f"  {inject} seed={seed} {scen} rate={rate:.2f} done "
                            f"({n_done} runs, {time.time() - t_start:.0f}s)")
                    self.flush()
        self.flush()
        log(f"Finished {n_done} new runs in {time.time() - t_start:.0f}s -> {self.res_path}")

    def _save_preds(self, inject, seed, scen, rate, model, strat, pred, mobs):
        """preds/<run>.npz: predicted class code per test flow (index into classes), visible gap flag,
        attacker-manipulated flag. preds/test_index.parquet holds ts and label in the same order."""
        d = self.out / "preds"
        if not (d / "test_index.parquet").exists():
            d.mkdir(exist_ok=True)
            pd.DataFrame({"ts": self.ts_te, "label": self.yte.to_numpy()}).to_parquet(d / "test_index.parquet")
            (d / "classes.json").write_text(json.dumps(self.classes))
        code = {k: i for i, k in enumerate(self.classes)}
        p = np.array([code.get(x, -1) for x in np.asarray(pred).astype(str)], dtype=np.int8)
        adv = getattr(self, "_adv_rows", None)
        adv = np.zeros(len(p), bool) if adv is None else np.asarray(adv, bool)
        name = "__".join([inject, str(seed), scen, f"{rate:g}", model, strat])
        name = re.sub(r"[^A-Za-z0-9_.@+~=-]", "_", name)
        np.savez_compressed(d / f"{name}.npz", pred=p, gap=mobs.any(axis=1), adv=adv)

    def _one(self, inject, seed, scen, rate, model, strat, Xtr_m, Xte_m, mte, mtr):
        c = self.cfg
        cols = list(self.enc.columns)
        dropped = []
        mode, _ = parse_inject(inject)
        silent = split_struct(scen)[1]
        # what the pipeline can SEE as missing: nothing when the loss is silent (~struct)
        mobs = np.zeros_like(mte) if silent else mte
        if strat == "drop_retrain":
            ref = (np.zeros_like(mtr) if silent else mtr) if (mode == "both" and mtr is not None) else mobs
            frac = ref.mean(axis=0)
            dropped = [col for col, f in zip(cols, frac) if f > c.drop_threshold]
            if len(dropped) == len(cols):  # nothing left to retrain on -> behave like median
                dropped = ["ALL(fallback:median)"]
            else:
                cols = [col for col in cols if col not in dropped]
        base_strat, _ = parse_strategy(strat)
        if mode == "test":
            train_key = ("test", seed)
        elif mode == "both":
            train_key = (inject, seed, scen, rate)
        else:
            train_key = (inject, seed, inject_train_scenario(inject) or scen)
        imp, imp_fit_s, imp_ref = self._imputer(strat, cols, seed, train_key, Xtr_m)
        if mode == "train_fixed":
            # model depends only on the (fixed) training mask -> cache it across test rates
            pk = ("pair", inject, model, seed, inject_train_scenario(inject) or scen, strat, tuple(cols))
            if pk in self.cache:
                m = self.cache[pk]
                fit_s = 0.0
            else:
                m, fit_s = self._fit(model, seed, imp_ref["Xtr_t"](), self.ytr, None)
                tr_scen = inject_train_scenario(inject) or scen
                self.cache = {k: v for k, v in self.cache.items()
                              if not (k[0] == "pair" and k[4] != tr_scen)}  # keep memory bounded
                self.cache[pk] = m
        else:
            cache_key = (model, seed, tuple(cols), base_strat == "indicator") if mode == "test" else None
            if cache_key is not None and cache_key in self.cache:
                m, fit_s = self.cache[cache_key], 0.0
            else:
                m, fit_s = self._fit(model, seed, imp_ref["Xtr_t"](), self.ytr, cache_key)
        gen = (inject, seed, scen, rate)
        if self._te_gen != gen:
            self.te_cache, self._te_gen = {}, gen
        tk = (strat, tuple(cols))
        if tk not in self.te_cache:
            t0 = time.time()
            Xt = imp.transform(Xte_m[cols], self.ts_te)
            self.te_cache[tk] = (Xt, time.time() - t0, self._imp_error(Xt, cols, mobs))
        Xte_t, imp_s, imp_err = self.te_cache[tk]
        t0 = time.time()
        pred = m.predict(Xte_t)
        ev_s = imp_s + time.time() - t0
        rec = {"split": c.split, "inject": inject, "model": model, "seed": seed, "scenario": scen,
               "rate": rate, "strategy": strat,
               "test_missing_cells_pct": round(100 * float(mte.mean()), 3),
               "test_rows_affected_pct": round(100 * float(mte.any(axis=1).mean()), 3),
               "n_features_used": Xte_t.shape[1], "dropped_features": "|".join(dropped),
               "fit_s": round(fit_s, 2), "eval_s": round(ev_s, 2),
               "impute_s": round(imp_s, 2), "imputer_fit_s": round(imp_fit_s, 2), **imp_err}
        rec.update(metrics(self.yte, pred, self.classes, self.major))
        rec.update(self._adv_metrics(pred, mobs))
        if c.save_preds:
            self._save_preds(inject, seed, scen, rate, model, strat, pred, mobs)
        if rate == 0 and strat == "median":
            from sklearn.metrics import confusion_matrix
            cm = pd.DataFrame(confusion_matrix(self.yte, pred, labels=self.classes),
                              index=pd.Index(self.classes, name="true"), columns=self.classes)
            cm.to_csv(self.out / f"confusion_clean_{c.split}_{inject.replace('/', '_')}_{model}_seed{seed}.csv")
        for k in ("macro_f1", "macro_f1_major", "weighted_f1", "accuracy", "binary_f1", "attack_recall", "normal_fpr"):
            rec[k] = round(float(rec[k]), 5)
        return rec


# ----------------------------------------------------------------------
# Summary, ranking, plots, report
# ----------------------------------------------------------------------
CONTEXT_STRATEGIES = {"locf"}  # use temporal neighbours -> reported separately


def summarize(out_dir: str | Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import md_table

    out = Path(out_dir)
    r = pd.read_csv(out / "results.csv").drop_duplicates(KEY, keep="last")
    met = [m for m in ["macro_f1", "macro_f1_major", "binary_f1", "attack_recall", "normal_fpr",
                       "weighted_f1"] if m in r.columns]
    g = r.groupby(["split", "inject", "model", "scenario", "strategy", "rate"])
    summ = g[met].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    base = (summ[summ.rate == 0].groupby(["split", "inject", "model", "strategy"])["macro_f1_mean"]
            .mean().rename("clean_macro_f1"))
    summ = summ.join(base, on=["split", "inject", "model", "strategy"])
    summ["drop_vs_clean"] = summ["macro_f1_mean"] - summ["clean_macro_f1"]
    summ.to_csv(out / "summary.csv", index=False)

    # Ranking: mean macro-F1 over rates > 0 (area under degradation curve / n_rates)
    pos = summ[summ.rate > 0]
    rank = (pos.groupby(["split", "inject", "model", "scenario", "strategy"])["macro_f1_mean"]
            .mean().rename("mean_macro_f1_over_rates").reset_index())
    rank["rank"] = rank.groupby(["split", "inject", "model", "scenario"])["mean_macro_f1_over_rates"] \
        .rank(ascending=False, method="min")
    rank.to_csv(out / "ranking.csv", index=False)
    cf = rank[~rank.strategy.isin(CONTEXT_STRATEGIES)].copy()
    cf["rank"] = cf.groupby(["split", "inject", "model", "scenario"])["mean_macro_f1_over_rates"] \
        .rank(ascending=False, method="min")
    overall_cf = (cf.groupby(["split", "inject", "model", "strategy"])
                  .agg(mean_rank=("rank", "mean"), mean_macro_f1=("mean_macro_f1_over_rates", "mean"),
                       n_scenarios=("scenario", "nunique"))
                  .reset_index().sort_values(["split", "inject", "model", "mean_rank"]))
    overall_cf.to_csv(out / "ranking_overall_context_free.csv", index=False)
    best_cf = cf[cf["rank"] == 1].sort_values(["split", "inject", "model", "scenario"])
    overall = (rank.groupby(["split", "inject", "model", "strategy"])
               .agg(mean_rank=("rank", "mean"), mean_macro_f1=("mean_macro_f1_over_rates", "mean"),
                    n_scenarios=("scenario", "nunique"))
               .reset_index().sort_values(["split", "inject", "model", "mean_rank"]))
    overall.to_csv(out / "ranking_overall.csv", index=False)
    best = rank[rank["rank"] == 1].sort_values(["split", "inject", "model", "scenario"])

    # Plots: one figure per (split, inject, model), subplot per scenario
    figs = []
    for (sp, inj, mdl), d in summ.groupby(["split", "inject", "model"]):
        scens = sorted(d.scenario.unique(), key=lambda s: (s.startswith("feature:"), s))
        ncol = 4
        nrow = int(np.ceil(len(scens) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.3 * nrow), squeeze=False)
        for ax, sc in zip(axes.flat, scens):
            for st, e in d[d.scenario == sc].groupby("strategy"):
                e = e.sort_values("rate")
                ax.plot(e.rate, e.macro_f1_mean, marker="o", ms=3, label=st)
                if e.macro_f1_std.notna().any():
                    ax.fill_between(e.rate, e.macro_f1_mean - e.macro_f1_std.fillna(0),
                                    e.macro_f1_mean + e.macro_f1_std.fillna(0), alpha=0.15)
            ax.set_title(sc, fontsize=10); ax.set_xlabel("missing rate"); ax.set_ylabel("macro-F1")
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(scens):]:
            ax.axis("off")
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9)
        fig.suptitle(f"Macro-F1 vs missing rate — model={mdl}, inject={inj}, split={sp}")
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        fn = f"curves_{sp}_{str(inj).replace('/', '_')}_{mdl}.png"
        fig.savefig(out / fn, dpi=110); plt.close(fig)
        figs.append(fn)

    # Feature-loss table (rate 1.0)
    fl = summ[(summ.scenario.str.startswith("feature:")) & (summ.rate == 1.0)]
    fl_t = (fl.pivot_table(index=["model", "scenario"], columns="strategy", values="macro_f1_mean")
            .round(4).reset_index()) if len(fl) else pd.DataFrame()

    at = summ[np.isclose(summ.rate, 0.4)]
    at_t = (at.pivot_table(index=["inject", "model", "scenario"], columns="strategy",
                           values="macro_f1_mean").round(4).reset_index()) if len(at) else pd.DataFrame()
    diag = json.loads((out / "diagnostics.json").read_text()) if (out / "diagnostics.json").exists() else {}
    L = ["# Missing-data experiments — TON_IoT network flows",
         f"Runs: {len(r):,}. Config: `config.json`. Metrics averaged over seeds.\n",
         f"> Temporal class clustering of the evaluation set: "
         f"{diag.get('eval_pct_flows_whose_previous_flow_has_same_class', '?')}% of flows have a "
         "same-class predecessor in time. LOCF exploits this; read LOCF against hotdeck.\n",
         "## Strategy ranking WITHOUT temporal-context strategies (main result)",
         "Mean rank across scenarios; macro-F1 averaged over rates > 0. LOCF excluded (see caveat).",
         md_table(overall_cf),
         "## Best context-free strategy per scenario", md_table(best_cf),
         "## Ranking including LOCF (for reference only)", md_table(overall),
         "## Macro-F1 at 40% missing", md_table(at_t),
         "## Complete loss of one feature (rate 1.0)", md_table(fl_t),
         "## Degradation curves"] + [f"![{f}]({f})" for f in figs]
    (out / "EXPERIMENT_REPORT.md").write_text("\n".join(L) + "\n")
    log(f"Summary written: {out / 'EXPERIMENT_REPORT.md'}")
    return summ
