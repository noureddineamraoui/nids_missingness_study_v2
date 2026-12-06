# Reproducing the study

Everything in the paper is produced by this repository from three public datasets. All experiments ran on
Google Colab Pro (Tesla T4 GPU); a full pass takes roughly two to three days of runtime.

## 1. Data

| Dataset | What to download | Expected location (`DATA_ROOT`) |
|---|---|---|
| TON_IoT (UNSW Canberra) | the network-flow (Zeek) CSV files of the network dataset | `.../data/ton_iot` |
| UNSW-NB15 | the four full CSVs `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` (headerless) | `.../data/unsw_nb15` |
| CIC IoT-DIAD 2024 | the anomaly-detection flow features (CICFlowMeter CSVs, folder per attack) | `.../data/cic_iot_diad24` |

## 2. Build each dataset (deduplication, chronological split, leakage audit)

```bash
python scripts/build_dataset.py --dataset toniot         --data-root $TON  --out $OUT/toniot/toniot_nf_cap50k.parquet
python scripts/build_dataset.py --dataset unsw_nb15      --data-root $UNSW --out $OUT/unswnb15/unsw_nf_cap50k.parquet
python scripts/diad_label_check.py --data-root $DIAD --out $OUT/cic_iot_diad24/diad_label_check
python scripts/build_dataset.py --dataset cic_diad_clean --data-root $DIAD --out $OUT/cic_iot_diad24/diad_nf_cap50k.parquet
```
Defaults: 50,000 flows per class, seed 42, conflicting vectors kept. Each build writes `<name>.meta.json` and
`<name>.audit.md` (the leakage and signal audit). The original TON_IoT build predates the built-in audit: rebuild it
with the same settings into `$OUT/toniot/audit_rebuild/` (notebook 02, section "WP7 gaps"), check that it is
row-identical to the experiment dataset, and the figure script reads the audit from there.

## 3. Experiments

`run_experiments.py --dataset <parquet> --out-dir $OUT/<dataset>/<folder> --preset <preset> [options]`.
Every run is appended to `<folder>/results.csv`; re-running a command resumes where it stopped. Use a GPU runtime.

| Folder | Preset and options | Content (paper section) |
|---|---|---|
| `exp_main` | `main --models dt`, then `hgb`, then `rf` | 8 simple strategies × 11 scenarios, clean training |
| `exp_main_gpu` | `main_gpu --device cuda` | same for XGBoost and the MLP |
| `exp_random_clean` | `random_clean` | clean macro-F1 on the random split, 5 models × 3 seeds (Table 4) |
| `exp_main_random` | `main --split random` (TON_IoT: `--models hgb --seeds 0`) | full random-split grid (robustness of the rankings) |
| `exp_train_missing` | `train_missing` | missingness in training and test at the same rate |
| `sens_mismatch` | `sens_mismatch` | train at 30%, test at 0–60% |
| `sens_conn_mcar`, `sens_knn_ref` | (TON_IoT only) | sensitivity checks |
| `exp_strong` | `strong` | MICE, MissForest, DAE vs median and KNN, 5 models |
| `exp_strong_train30` | `strong_train30` | strong imputers with 30% missing cells in training |
| `exp_strong_train30_rows` | `strong_train30_rows` | the same with only half of the training rows masked |
| `exp_select` | `select`, then `scripts/selection_report.py --val-dir … --test-dir …/exp_strong` | imputer selection by masked validation |
| `exp_adv` | `adv` | attacker-induced missingness, clean training |
| `exp_adv_defence` | `adv_defence` | defences: random gaps / attack pattern in training |
| `exp_quick`, `strong_quick`, `adv_quick` | sanity checks | not used in the paper |
| `exp_global_clean`, `exp_global_strong`, `exp_global_select` | `--split global` (UNSW-NB15) | one time cut for all classes (revision B3) |
| `exp_strong_train15` | `strong_train30 --inject train@0.15` | all-row training with the same masked cells as the half-row regime (B7) |
| `exp_knn_budget` | `strong --strategies knn_2000 knn_5000 knn_20000` | KNN reference-set size (B5) |
| `exp_select_seeds` | `select --models dt hgb xgb --seeds 1 2` (UNSW-NB15: `0 1 2`) | more validation seeds (B1) |

The revision runs are collected in `notebooks/05_revision_runs.ipynb`.

Major revision (batch R, `notebooks/06_major_revision.ipynb`):

| Folder | Preset / options | Purpose |
|---|---|---|
| `exp_silent` | `silent` (TON_IoT) | visible (NaN) vs silent loss of dns / http / ssl logs; `~struct` writes Zeek's "no record" values instead of NaN, same masks |
| `exp_adv_weak` | `adv_weak --scenarios …` | black-box attacker (`adv:counts`, packet and byte counters) and capability (i) (application-layer fields, visible and `~struct`) |
| `exp_adv_preds`, `exp_gap_preds` | `adv` / `strong` subsets with `--save-preds` | per-flow predictions (`preds/*.npz`) for window-level detection and the window-level gap alarm |
| `exp_adv_defence15` | `adv_defence15` | 15% all-row MCAR training as a defence |

The notebooks `notebooks/02_…` (TON_IoT), `03_unsw_nb15` and `04_cic_iot_diad` contain these commands in order.

## 4. Figures, tables and statistics

```bash
python scripts/paper_figures.py --outputs $OUT --out paper/
```
`$OUT` is the outputs root with one folder per dataset (`toniot`, `unswnb15`, `cic_iot_diad24`) holding the
folders above and the `*.meta.json` build metadata. The script writes `fig1`–`fig7` (PNG, full page width),
`table1`–`table10` (CSV) and `TABLES.md`. Statistical tests: runs are aggregated into (model, scenario) blocks; Friedman across the five imputers per dataset;
Wilcoxon signed-rank tests against KNN on the blocks with Holm correction; 95% CIs from a bootstrap that resamples whole
scenarios (4,000 resamples, seed 0).

## 5. Environment

Record the versions once per runtime: `python scripts/env_report.py > $OUT/ENVIRONMENT.txt`.
Requirements are in `requirements.txt`.

## Known sources of variation
- **KNN backend:** on a GPU runtime KNN imputation runs in PyTorch (float32); on a CPU runtime scikit-learn
  is used. On tie-heavy flood traffic (CIC IoT-DIAD) the two pick different tied neighbours (HGB −0.023
  macro-F1 on average). The WP4+ experiments all used the PyTorch backend; compare strategies within a run.
- **GPU non-determinism:** XGBoost (CUDA) and the MLP can differ in the third decimal between runs.
- **HGB on CIC IoT-DIAD** is seed-sensitive (clean macro-F1 0.747 / 0.805 / 0.802).
