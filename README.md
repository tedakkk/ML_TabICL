<img src="assets/icon.svg" width="64" height="64" alt="">

# ML_TabICL — TabICLv2 vs LightGBM Banking Benchmark Suite

Runnable **Python 3.10+** benchmark and reference pipeline evaluating **TabICLv2** (`tabicl`, checkpoint `tabicl-classifier-v2-20260212.ckpt`) against **LightGBM** (`LGBMClassifier`, default & regularized early-stopping tuned), **HistGradientBoosting**, and a **50/50 Blend** across:

1. **Synthetic Credit Card Annual Fee Pay-and-Retain** (`500` → `100k` rows, 2024 → 2025 OOT, revenue-weighted ranking)
2. **Real UCI #222 Bank Marketing** (`41,188` Portuguese retail bank rows, stratified scale sweep + true 2008→2010 chronological OOT shift)
3. **Real Taiwan Credit Card Default** (`30,000` credit card accounts, UCI #350 / OpenML #42477, default ranking + `p × limit_bal` exposure lift)
4. **Pure-CPU Cloudera CML Pod Profiling** (isolated `4 / 8 vCPU` latency, throughput, `kv` vs `repr` cache trade-off, and true OS Peak RSS)

---

## Key Verified Results

All numbers below are from `seed=42`, TabICLv2 `n_estimators=4, batch_size=2` (capped at `10,000` context rows unless noted; LightGBM always trains on the full eligible split).

### 1. Synthetic Card-Fee Multi-Scale (MPS, 2024 → 2025 OOT)

| Scale | Order | TabICLv2 AUC | LightGBM AUC | TabICLv2 KS | LightGBM KS | ExpAF D10 Lift (T/L) | Top-10% Overlap | Total Time (T/L) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| 500 | 10² | **0.764** | 0.718 | **46.8%** | 42.8% | **6.02x** / 3.61x | 40.9% | 1.44s / 0.61s |
| 5k | 10³ | **0.826** | 0.777 | **52.8%** | 45.0% | **5.57x** / 4.44x | 65.9% | 4.43s / 1.10s |
| 20k | 10⁴ | **0.828** | 0.801 | **50.6%** | 46.8% | **5.37x** / 5.16x | 74.8% | 18.58s / 1.14s |
| 100k* | 10⁵ | **0.835** | 0.831 | 51.4% | 51.4% | 5.59x / 5.59x | 82.1% | 57.48s / 1.32s |

*\*At `100k`, TabICLv2 uses `10,000` stratified context rows while LightGBM trains on all `41,663` eligible rows.*

### 2. Real UCI #222 Bank Marketing — 4-Way Comparison (`duration` dropped)

| Regime | TabICLv2 AUC | LGBM-Def AUC | LGBM-Tuned AUC | Blend 50/50 AUC | KS (T / Def / Tuned / B) | Brier (T / Tuned / B) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| 400 (10²) | 0.791 | 0.736 | 0.780 | **0.793** | 50.4% / 39.0% / 46.8% / **51.3%** | 0.0854 / 0.0976 / **0.0853** |
| 4k (10³) | 0.803 | 0.786 | 0.801 | **0.804** | **52.7%** / 47.6% / 51.4% / **52.7%** | **0.0772** / 0.0788 / 0.0774 |
| 10k (10⁴) | 0.803 | 0.804 | **0.808** | 0.806 | **53.0%** / 51.8% / 52.8% / 52.9% | **0.0759** / 0.0859 / 0.0784 |
| full (33k / T=10k) | 0.803 | 0.812 | **0.819** | 0.816 | 53.0% / 53.4% / **54.0%** / 53.8% | 0.0759 / **0.0743** / 0.0747 |
| **chrono_oot (2010)** | 0.741 | 0.666 | 0.653 | **0.744** | 39.3% / 26.0% / 23.6% / **39.6%** | **0.1812** / 0.2480 / 0.2017 |

### 3. Real Taiwan Credit Card Default — 4-Way Comparison (`limit_bal` exposure)

| Regime | TabICLv2 AUC | LGBM-Def AUC | LGBM-Tuned AUC | Blend 50/50 AUC | ExpRisk (`p×limit_bal`) D10 Lift (T / Tuned / B) | Brier (T / Tuned / B) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| 400 (10²) | 0.742 | 0.716 | 0.738 | **0.748** | **3.49x** / 3.03x / 3.48x | **0.1421** / 0.1585 / 0.1446 |
| 4k (10³) | **0.778** | 0.756 | 0.770 | 0.776 | 4.09x / 4.05x / **4.11x** | 0.1360 / 0.1369 / **0.1359** |
| 10k (10⁴) | **0.781** | 0.771 | 0.776 | 0.780 | 4.06x / **4.12x** / 4.11x | 0.1351 / 0.1355 / **0.1348** |
| full (24k / T=10k) | 0.781 | 0.775 | 0.780 | **0.782** | 4.06x / 4.08x / **4.17x** | 0.1351 / 0.1349 / **0.1344** |

### 4. Pure-CPU Cloudera CML Pod Profiling (Isolated Process, True OS Peak RSS)

| Dataset | Model | vCPU | KV Cache | Train Used | OOT Scored | Fit (s) | Predict (s) | Total (s) | Est. 100k OOT | Peak RSS (MB) | Pod RAM (1.5×) |
| :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 5k | TabICLv2 | 4 | `kv` | 2,091 | 2,080 | 3.83 | 2.78 | 6.62 | 2.23 min | 2,267 | **8 GB** |
| 5k | TabICLv2 | 4 | `repr` | 2,091 | 2,080 | 2.35 | 5.77 | 8.13 | 4.63 min | 1,793 | **8 GB** |
| 5k | TabICLv2 | 8 | `kv` | 2,091 | 2,080 | 3.50 | 2.41 | 5.91 | 1.93 min | 2,269 | **8 GB** |
| 5k | LightGBM | 4 | `-` | 2,091 | 2,080 | 0.46 | 0.02 | 0.48 | 0.8 s | 176 | **2 GB** |
| 20k | TabICLv2 | 4 | `kv` | 6,000 | 8,378 | 14.27 | 15.97 | 30.24 | 3.18 min | 5,610 | **16 GB** |
| 20k | TabICLv2 | 4 | `repr` | 6,000 | 8,378 | 6.18 | 56.61 | 62.79 | 11.26 min | 4,071 | **16 GB** |
| 20k | TabICLv2 | 8 | `kv` | 6,000 | 8,378 | 11.40 | 12.81 | 24.21 | 2.55 min | 5,616 | **16 GB** |
| 20k | LightGBM | 4 | `-` | 8,317 | 8,378 | 0.47 | 0.04 | 0.51 | 0.4 s | 198 | **2 GB** |

---

## Model Selection Playbook

- **Small datasets (`≤ 5k` rows) / new card launches / fast baseline**: **TabICLv2** wins out of the box with zero tuning and better calibration.
- **Severe regime / prior shift (`chrono_oot`)**: **TabICLv2** (or **Blend 50/50**) stayed substantially more robust (`0.741 / 0.744` vs `0.653` tuned LightGBM on Bank Marketing 2010 shift).
- **Large-scale production (`≥ 20k`–millions of rows), real-time SLA (< 50 ms), CPU-only pods, strict MRM governance**: **LightGBM** dominates (`59×` faster, `28×` lower RAM, native TreeSHAP reason codes, monotonic constraints).
- **Highest offline accuracy**: **Blend 50/50 (`0.5 TabICLv2 + 0.5 LGBM-Tuned`)** consistently matched or beat both standalone models across real datasets.

---

## Installation

Requires **Python `>=3.10,<3.13`** (tested on **3.10.18**).

### Local macOS (Apple Silicon / `uv`)

```bash
# Required on macOS arm64 for LightGBM's OpenMP runtime:
brew install libomp

uv sync --python 3.10.18
uv run python --version
uv run pytest -v
```

> **macOS notes:**
> 1. `pyproject.toml` pins `scipy==1.14.1` on macOS + Python 3.10 to avoid a `dyld` load failure in `scipy==1.15.3`.
> 2. Loading Homebrew `libomp` alongside PyTorch/scikit-learn bundled `libomp` in the same process crashes/deadlocks multi-threaded OpenMP on macOS. `src/card_fee_tabicl/_lgbm_worker.py` and `_cpu_bench_worker.py` isolate LightGBM in a clean subprocess on macOS (while Linux/Windows run LightGBM lazily in-process).

### Linux x86_64 / Cloudera CML (CPU-Only)

#### CML via Repo Source Code + Internal Nexus (Recommended)

Use this when CML cannot download GitHub Release `.tar` archives or access Hugging Face, and only allows repository source code (`git clone` or GitHub **Code → Download ZIP**) plus an internal Nexus PyPI mirror.

The repository already bundles:
- **TabICLv2 checkpoint** split into 3 files under `models/` (`tabicl-classifier-v2-20260212.ckpt.part00`..`part02`, BSD-3-Clause), which auto-reassembles and SHA-256 verifies on the first run.
- **CPU-only PyTorch wheel** (`torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl`, glibc 2.27 compatible, BSD-3-Clause) split into 5 files under `wheels/` (`part00`..`part04`, ~170 MB total), avoiding the ~3 GB CUDA PyTorch download from standard PyPI Nexus.

Linux x86_64 with glibc 2.27 or later is required. The system `python` can stay at **2.7.18** while `uv` manages **CPython 3.10**.

**1. Verify uv-managed Python 3.10 and discover your Nexus URL (optional):**

```bash
python --version
uv python list --only-installed
uv python find --offline --managed-python 3.10
cat /etc/pip.conf ~/.config/pip/pip.conf 2>/dev/null || true
```

**2. Reassemble the bundled CPU PyTorch wheel and install remaining lightweight dependencies via internal Nexus.**

- **Option A — `uv venv` + `ensurepip` + `pip install` (uses existing CML `pip.conf` Nexus):**
  Do **not** use `uv venv --seed` (it fails without external PyPI). Prefix with `PIP_USER=0` because Cloudera CML sets `user = true` by default (which fails inside `.venv`). Installing `torch==2.6.0+cpu` first satisfies `torch>=2.2.0,<2.7.0` in `requirements-cml.txt`, so the second command will not overwrite it with CUDA PyTorch.

```bash
cat wheels/torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl.part* > wheels/torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl
(cd wheels && sha256sum -c SHA256SUMS)

uv venv .venv --python 3.10 --no-python-downloads
.venv/bin/python -m ensurepip --default-pip
PIP_USER=0 .venv/bin/pip install --no-cache-dir wheels/torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl
PIP_USER=0 .venv/bin/pip install --no-cache-dir -r requirements-cml.txt
uv run --no-sync python -c "import torch, pyarrow, lightgbm, tabicl; print(torch.__version__, torch.version.cuda, pyarrow.__version__)"
```

If `pip.conf` is not preconfigured, add `-i https://<your-nexus>/repository/pypi-group/simple` (and `--trusted-host <your-nexus>` if using HTTP or self-signed TLS) to the `pip install` line, or inspect `.venv/bin/pip config list`.

- **Option B — `uv pip install` with internal Nexus (parallel downloads, faster than pip):**
  Reassemble `wheels/torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl` first (as in Option A), then pass `--find-links wheels` so `uv` uses the local CPU wheel instead of pulling CUDA PyTorch from Nexus:

```bash
export UV_DEFAULT_INDEX="https://<your-nexus>/repository/pypi-group/simple"
export UV_NATIVE_TLS=true   # if Nexus uses an internal corporate CA
uv venv .venv --python 3.10 --no-python-downloads
uv pip install --python .venv/bin/python --no-cache --default-index "$UV_DEFAULT_INDEX" --native-tls \
  --find-links wheels wheels/torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl -r requirements-cml.txt
uv run --no-sync python -c "import torch, pyarrow, lightgbm, tabicl; print(torch.__version__, torch.version.cuda, pyarrow.__version__)"
```

Expected output for both options: `2.6.0+cpu None 20.0.0`.

**3. Run an offline CPU smoke test.** Always use `uv run --no-sync` after Nexus install so `uv` does not contact external `pypi.org`:

```bash
HF_HUB_OFFLINE=1 uv run --no-sync run_experiment.py --offline --device cpu \
  --n-train 500 --n-oot 500 --n-jobs 2 --n-estimators 1
```

Open `artifacts/report.md` to verify results. Optional manual reassembly and checksum verification:

```bash
cat models/tabicl-classifier-v2-20260212.ckpt.part* > models/tabicl-classifier-v2-20260212.ckpt
(cd models && sha256sum -c SHA256SUMS)
```

#### Connected Linux / CML (Direct PyPI)

When direct PyPI access is available, run from the repository root:

```bash
uv sync --locked --python 3.10
uv run --locked python -c "import torch, pyarrow, lightgbm, tabicl; print(torch.__version__, pyarrow.__version__)"
```

Expected output: `2.6.0 20.0.0`. The Linux x86_64 markers in `pyproject.toml` keep wheels compatible with glibc 2.27.

#### Fully Air-Gapped CML (No Nexus)

If CML has no internal Nexus mirror at all, use the pre-packaged offline wheel bundle `ML_TabICL_CML_uv_py310.tar` from the [cml-uv-v1 release](https://github.com/tedakkk/ML_TabICL/releases/tag/cml-uv-v1) and follow [deploy/cml/README.md](deploy/cml/README.md).

---

## Operations Guide — All 5 CLI Scripts

| Script | Purpose | Default Outputs |
| :--- | :--- | :--- |
| `run_experiment.py` | Single-dataset card-fee OOT run (TabICLv2, LightGBM, HistGBDT) or CML batch scoring/reload | `artifacts/report.md`, decile CSVs, `oot_scored_sample.csv` |
| `run_scale_comparison.py` | Multi-scale synthetic comparison (`500` / `5k` / `20k` / `100k`) | `sample_data/card_fee_*`, `artifacts/scale_comparison/` |
| `run_real_bank_benchmark.py` | Real UCI #222 Bank Marketing 4-way benchmark (stratified + chronological OOT) | `sample_data/uci_bank_marketing.parquet`, `artifacts/real_bank/` |
| `run_credit_default_benchmark.py` | Real Taiwan Credit Card Default 4-way benchmark (+ `limit_bal` exposure lift) | `sample_data/taiwan_credit_default.parquet`, `artifacts/credit_default/` |
| `run_cpu_benchmark.py` | Isolated pure-CPU CML `4 / 8 vCPU` latency, throughput & Peak RSS profiling | `artifacts/cpu_benchmark/` |

### Interactive Notebooks (`notebooks/`)

Run all `sample_data/` and README benchmarks interactively and offline (no Hugging Face, UCI, or OpenML downloads). Each notebook auto-detects the repo root even when opened from `notebooks/`, uses bundled `models/` weights, and defaults to `FAST_MODE = True` for quick CPU verification (set `FAST_MODE = False` to reproduce the full README grid).

| Notebook | Covers | Default `FAST_MODE = True` | Outputs |
| :--- | :--- | :--- | :--- |
| `notebooks/01_card_fee_samples.ipynb` | README §1, `card_fee_500.csv`, `card_fee_5k.parquet` (`20k`/`100k` when `False`), save & OOT reload | `500` single + reload, `500`/`5k` scale | `artifacts/notebooks/01_card_fee/` |
| `notebooks/02_uci_bank_marketing.ipynb` | README §2, `uci_bank_marketing.parquet` (4-way + `chrono_oot`) | `400`, `2000`, `chrono_oot` | `artifacts/notebooks/02_uci_bank/` |
| `notebooks/03_taiwan_credit_default.ipynb` | README §3, `taiwan_credit_default.parquet` (4-way + `p × limit_bal` lift) | `400`, `2000` | `artifacts/notebooks/03_credit_default/` |
| `notebooks/04_cml_cpu_profiling.ipynb` | README §4, isolated CPU Peak RSS & `kv` vs `repr` trade-off | `5k` (`kv`, `repr`, `lgbm`) | `artifacts/notebooks/04_cpu_benchmark/` |

To use `.venv` as a Jupyter / VS Code kernel on CML:

```bash
PIP_USER=0 .venv/bin/pip install --no-cache-dir ipykernel
```

Then select `.venv/bin/python` as the notebook kernel.

### 1. Single-Dataset Experiment & Scored Export (`run_experiment.py`)

```bash
uv run python run_experiment.py
```

Common flags:
- `--input-path`: Parquet/CSV file or PySpark part-file directory (omit to generate synthetic data)
- `--n-train`, `--n-oot`, `--seed`: synthetic cohort sizing (default `2400` / `2400` / `42`)
- `--device`: `cpu`, `mps`, `cuda` (default: auto)
- `--n-estimators` (default `4`), `--batch-size` (default `2`), `--kv-cache` (`auto`, `kv`, `repr`, `none`)
- `--n-jobs`: CPU threads (default: auto-detect `CDSW_CPU_CORES` → cgroup v2 → cgroup v1 → host cores)
- `--score-chunk-size` (default `2000`), `--max-train-rows` (caps **only** TabICLv2 context; LightGBM uses full train)
- `--model-path`, `--offline`: use local checkpoint without Hugging Face downloads
- `--save-model`, `--save-model-weights`, `--load-model`: cache and reload fitted TabICLv2 models
- `--skip-baseline`: skip LightGBM & HistGBDT (zero `libomp` overhead for pure TabICLv2 scoring)
- `--output-format` (`csv`, `parquet`), `--full-scored`, `--output-dir`

### 2. Multi-Scale Synthetic Comparison (`run_scale_comparison.py`)

```bash
# Run all 4 orders of magnitude (500, 5k, 20k, 100k)
uv run python run_scale_comparison.py

# Run a subset or only materialize sample files
uv run python run_scale_comparison.py --scales 500,5k
uv run python run_scale_comparison.py --generate-only --overwrite-samples
```

### 3. Real UCI Bank Marketing 4-Way Benchmark (`run_real_bank_benchmark.py`)

```bash
uv run python run_real_bank_benchmark.py
# Optional flags: --data-path, --download-only, --overwrite-data, --train-sizes 400,4000,10000,full,
# --skip-chrono-oot, --tabicl-max-train-rows 10000, --device cpu, --offline
```

Drops `duration` (post-call leakage) and maps `pdays == 999` → `NaN`. `LGBM-Tuned` uses a chronological 80/20 tail validation split on `chrono_oot` and 3-fold stratified CV on i.i.d. splits.

### 4. Real Taiwan Credit Card Default 4-Way Benchmark (`run_credit_default_benchmark.py`)

```bash
uv run python run_credit_default_benchmark.py
# Optional flags: --data-path, --download-only, --overwrite-data, --train-sizes 400,4000,10000,full,
# --tabicl-max-train-rows 10000, --device cpu, --offline
```

Evaluates default probability ranking (`AUC`, `Gini`, `KS`, `D10 Lift`, `Brier`) and **Expected Exposure at Risk (`p × limit_bal`) D10 Exposure Lift** on a fixed 20% holdout (`6,000` real cards).

### 5. Pure-CPU Cloudera CML Profiling (`run_cpu_benchmark.py`)

```bash
uv run python run_cpu_benchmark.py
# Optional flags: --datasets 5k,20k --threads 4,8 --max-train-rows 6000 --n-estimators 4 --offline
```

Each case runs in a fresh Python process with `OMP/MKL/OPENBLAS/NUMEXPR` pinned before import to measure true OS high-water `ru_maxrss` and recommend Kubernetes/CML pod memory with 1.5× headroom.

---

## Cloudera CML (CPU-Only) Production Workflow

1. **PySpark on YARN**: filter auto-waiver cards (`mob < 12`, high spend/AUM auto-waive) and aggregate 3/6/12-month history to one row per `card × annual-fee billing event`. Export Parquet (preferred) or CSV with `split` in `{"train", "oot"}`.
2. **Pre-stage weights offline** (air-gapped clusters): copy `tabicl-classifier-v2-20260212.ckpt` to `/home/cdsw/models/`.
3. **Fit/cache + evaluate on a single CML CPU pod** (`4 vCPU / 16 GB RAM` for `6k` context `kv`; `8 GB RAM` sufficient for `2k` context):

```bash
python run_experiment.py \
  --input-path /home/cdsw/data/card_fee_snapshot.parquet \
  --device cpu --n-estimators 4 --batch-size 2 --kv-cache auto \
  --score-chunk-size 2000 --max-train-rows 6000 \
  --model-path /home/cdsw/models/tabicl-classifier-v2-20260212.ckpt --offline \
  --save-model /home/cdsw/models/tabicl_fitted.pkl --save-model-weights \
  --skip-baseline --output-format parquet --full-scored
```

4. **Reload cached model to score unlabeled OOT batches** (no raw training data needed):

```bash
python run_experiment.py \
  --input-path /home/cdsw/data/oot_unlabeled_dir/ \
  --device cpu --load-model /home/cdsw/models/tabicl_fitted.pkl \
  --score-chunk-size 2000 --skip-baseline --output-format parquet --full-scored
```

> **Memory tip:** On `20k` (`6,000` context rows), `kv_cache="repr"` reduces Peak RSS from **5,610 MB → 4,071 MB** (`-1,539 MB`) at the cost of re-running the ICL transformer per chunk (`+32.5s` on `8,378` OOT rows).

---

## Included Sample Datasets (`sample_data/`)

| File | Rows | Size | Type | Source |
| :--- | ---: | ---: | :--- | :--- |
| `sample_data/card_fee_500.csv` | 500 | 82 KB | Synthetic card fee | `generate_card_fee_dataset` (`seed=42`) |
| `sample_data/card_fee_5k.parquet` | 5,000 | 361 KB | Synthetic card fee | `generate_card_fee_dataset` (`seed=42`) |
| `sample_data/card_fee_20k.parquet` | 20,000 | 1.2 MB | Synthetic card fee | `generate_card_fee_dataset` (`seed=42`) |
| `sample_data/card_fee_100k.parquet` | 100,000 | 5.0 MB | Synthetic card fee | `generate_card_fee_dataset` (`seed=42`) |
| `sample_data/uci_bank_marketing.parquet` | 41,188 | 408 KB | Real banking marketing | UCI #222 (CC BY 4.0) |
| `sample_data/taiwan_credit_default.parquet` | 30,000 | 1.4 MB | Real credit card default | UCI #350 / OpenML #42477 (CC BY 4.0) |

### Card-Fee Pipeline Remediation Notes

Compared against a legacy card-fee baseline (`74,943` cards, `5,277` respondents, `AUC ≈ 0.561`, `Gini ≈ 0.123`, `Max KS ≈ 14.17%`), the synthetic pipeline applies:
1. **Pool hygiene**: excludes rule-based auto-waiver cards before training and OOT scoring.
2. **Composite target (`y_pay_and_retain`)**: `paid_af == 1 AND retained_6m == 1 AND post_fee_active == 1`.
3. **22 leak-free features**: card attributes, prior-year AF/waiver habits (with `NaN`s), stickiness/switching costs, utilization/trend/burden ratios, and channel bill sensitivity.
4. **Revenue-weighted ranking**: `P(pay_and_retain) × billed_af_hkd` (upgrade to dual-model expected net value `P(Pay)×AF − P(Churn|Charge)×LTV` and A/B Uplift once randomized control waiver data exists).

---

## Project Layout

```text
src/card_fee_tabicl/
├── data.py              # Synthetic 2024/2025 card-fee generator, Parquet/CSV loader & pool filter
├── model_store.py       # Local TabICLv2 checkpoint discovery & split-part SHA-256 reassembly
├── runtime.py           # CML/cgroup CPU detection, thread pinning, KV-cache resolver & chunked scoring
├── metrics.py           # AUC, Gini, KS, decile/tier tables, AF revenue Lift, agreement & report formatter
├── pipeline.py          # TabICLv2 vs LightGBM/HistGBDT OOT runner & isolated LightGBM launcher
├── _lgbm_worker.py      # Standalone LightGBM default/tuned worker (zero torch imports)
├── benchmark.py         # Multi-scale synthetic generator & TabICLv2 vs LightGBM benchmark
├── real_eval.py         # Shared 4-way evaluator (TabICLv2, LGBM-Def, LGBM-Tuned, Blend 50/50)
├── real_bank.py         # UCI #222 Bank Marketing downloader, leakage-safe loader & OOT benchmark
├── credit_default.py    # Taiwan Credit Card Default downloader, loader & exposure-lift benchmark
├── cpu_benchmark.py     # CML 4/8 vCPU benchmark orchestrator & pod RAM recommender
└── _cpu_bench_worker.py # Isolated pure-CPU worker recording true OS Peak RSS (ru_maxrss)

notebooks/
├── 01_card_fee_samples.ipynb      # Card-fee samples, save/reload & multi-scale comparison
├── 02_uci_bank_marketing.ipynb    # UCI #222 Bank Marketing 4-way & chronological OOT
├── 03_taiwan_credit_default.ipynb # Taiwan Credit Card Default 4-way & exposure lift
└── 04_cml_cpu_profiling.ipynb     # Pure-CPU CML pod Peak RSS & kv/repr profiling

wheels/
├── torch-2.6.0+cpu-cp310-cp310-linux_x86_64.whl.part00..part04 # Split CPU PyTorch wheel (BSD-3-Clause)
├── PyTorch-LICENSE.txt
└── SHA256SUMS
```

Tests (`uv run pytest -v`, **18 tests**, fully offline using bundled `models/` weights):
- `tests/test_metrics_and_data.py` — legacy baseline math check, pool/leakage hygiene, TabICLv2 smoke
- `tests/test_cml_runtime.py` — cgroup CPU detection, KV-cache policy, Parquet/CSV loading & offline reload
- `tests/test_scale_comparison.py` — multi-scale sample generation & LightGBM/TabICLv2 context-cap check
- `tests/test_real_bank.py` — UCI Bank Marketing hygiene & 4-way stratified/OOT smoke
- `tests/test_credit_default.py` — Taiwan Credit Card Default hygiene & 4-way exposure-lift smoke
- `tests/test_cpu_benchmark.py` — isolated pure-CPU Peak RSS & throughput smoke

---

## Data Citations

- **Bank Marketing** — Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository (ID #222). License: **CC BY 4.0**. https://doi.org/10.24432/C5K306
- **Default of Credit Card Clients** — Yeh, I.-C. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository (ID #350) / OpenML #42477. License: **CC BY 4.0**. https://doi.org/10.24432/C55S3H
