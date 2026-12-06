#!/usr/bin/env python
"""Run missing-data experiments (scenario x rate x strategy x model x seed) and summarise.

Presets: quick (~minutes), main (full test-time grid), train_missing (missingness in train+test).
Any list option overrides the preset, e.g. --models hgb --seeds 0 1.

Colab:
    python scripts/run_experiments.py --dataset ".../toniot_nf_cap50k.parquet" \
        --out-dir ".../TON_IoT_study/exp_quick" --preset quick
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toniot_study.experiments import PRESETS, ExpConfig, Runner, summarize  # noqa: E402
from toniot_study.recovery import STRATEGIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=False)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="quick")
    ap.add_argument("--split", choices=["chrono", "random", "global"])
    ap.add_argument("--eval-on", choices=["test", "val"])
    ap.add_argument("--models", nargs="+", choices=["dt", "rf", "hgb", "xgb", "mlp"],
                    help="dt/rf/hgb: scikit-learn (CPU); xgb/mlp: GPU when available")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--rates", nargs="+", type=float)
    ap.add_argument("--scenarios", nargs="+",
                    help="mcar | mnar | group:<conn|dns|ssl|http|weird> | burst[:group] | feature:<name> | "
                         "adv:<target>[+bg<b>]; add ~struct for silent loss (structural codes, not NaN)")
    ap.add_argument("--strategies", nargs="+",
                    help=f"{STRATEGIES}, mice, missforest, dae, or knn_<N> (KNN with N reference rows)")
    ap.add_argument("--inject", nargs="+", help="test | both | train@<rate> (e.g. train@0.3)")
    ap.add_argument("--max-train", type=int)
    ap.add_argument("--knn-ref", type=int)
    ap.add_argument("--burst-window", type=int)
    ap.add_argument("--strong-fit-rows", type=int,
                    help="training rows used to fit mice/missforest (default 20000; dae uses >= 50000)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="GPU for torch KNN, xgb and mlp (auto = CUDA if available)")
    ap.add_argument("--knn-backend", choices=["auto", "torch", "sklearn"], default="auto",
                    help="auto = PyTorch KNN on CUDA if available, else scikit-learn")
    ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--save-preds", action="store_true",
                    help="write per-flow predictions to <out-dir>/preds (for window-level analysis)")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()
    if not a.summarize_only:
        if not a.dataset:
            ap.error("--dataset is required unless --summarize-only")
        kw = dict(dataset=a.dataset, out_dir=a.out_dir, split=a.split, eval_on=a.eval_on,
                  models=a.models, seeds=a.seeds, rates=a.rates, scenarios=a.scenarios,
                  strategies=a.strategies, inject=a.inject, max_train=a.max_train,
                  knn_ref=a.knn_ref, burst_window=a.burst_window, strong_fit_rows=a.strong_fit_rows)
        kw.update(device=a.device, knn_backend=a.knn_backend)
        if a.save_preds:
            kw.update(save_preds=True)
        cfg = ExpConfig.from_preset(a.preset, **kw)
        if a.no_class_weight:
            cfg.class_weight = None
        Runner(cfg).run()
    summarize(a.out_dir)


if __name__ == "__main__":
    main()
