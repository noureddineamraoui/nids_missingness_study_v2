#!/usr/bin/env python
"""Build the de-duplicated, capped, split study dataset (TON_IoT, UNSW-NB15, ...) + leakage audit.

Colab:
    python scripts/build_dataset.py --data-root "/content/drive/MyDrive/.../toniot" \
        --out "/content/drive/MyDrive/TON_IoT_study/toniot_nf_cap50k.parquet"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toniot_study.dataset import build_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="toniot", help="toniot | unsw_nb15 | cic_diad* | edgeiiot")
    ap.add_argument("--data-root", required=True,
                    help="folder with the dataset CSVs (searched recursively): Network_dataset_*.csv for "
                         "toniot, UNSW-NB15_1..4.csv for unsw_nb15")
    ap.add_argument("--out", required=True, help="output .parquet path (a .meta.json is written next to it)")
    ap.add_argument("--cap", type=int, default=50_000, help="max distinct flows per class (default 50k)")
    ap.add_argument("--conflict-policy", choices=["keep", "drop", "majority"], default="keep",
                    help="vectors shared by several classes: keep all / drop / keep majority class only")
    ap.add_argument("--include-text", action="store_true",
                    help="also use free-text fields (dns_query, http_uri, ssl_subject, ...)")
    ap.add_argument("--include-groups", nargs="*", default=[],
                    help="flagged groups to use as model features anyway (unsw_nb15: ttl, context)")
    ap.add_argument("--no-audit", action="store_true", help="skip the leakage / signal audit")
    ap.add_argument("--audit-per-class", type=int, default=20_000)
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--max-files", type=int, default=0, help="only first N files (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    build_dataset(a.data_root, a.out, dataset=a.dataset, cap=a.cap, conflict_policy=a.conflict_policy,
                  include_text=a.include_text, include_groups=tuple(a.include_groups),
                  chunksize=a.chunksize, seed=a.seed, max_files=a.max_files,
                  audit=not a.no_audit, audit_per_class=a.audit_per_class)


if __name__ == "__main__":
    main()
