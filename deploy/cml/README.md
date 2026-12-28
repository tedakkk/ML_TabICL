# Offline CML installation with uv

> **Have an internal Nexus PyPI mirror?** You can install directly from repo source code (with bundled split weights in `models/`) instead of downloading this `.tar` archive — see [README.md](../../README.md#cml-via-repo-source-code--internal-nexus-recommended).

Download [ML_TabICL_CML_uv_py310.tar](https://github.com/tedakkk/ML_TabICL/releases/download/cml-uv-v1/ML_TabICL_CML_uv_py310.tar) on a connected machine and transfer it to a fresh writable directory on CML. The archive includes the Linux wheels, offline lockfile, sample data and model weights. GitHub's source ZIP includes the split model weights under `models/`, but lacks the offline Python wheels.

**1. Check Python on CML.** Linux x86_64 with glibc 2.27 or later is required. The system `python` can stay at **2.7.18**. This bundle uses **CPython 3.10** already installed through uv.

```bash
python --version
uv python list --only-installed
uv python find --offline --managed-python 3.10
```

If the last command cannot find Python 3.10, make it available to the current CML user before continuing. The bundle disables Python downloads.

**2. Install once from the local wheels.** Run these commands in the directory containing the archive.

```bash
tar -xf ML_TabICL_CML_uv_py310.tar
cd ML_TabICL
sha256sum -c SHA256SUMS
uv sync --python 3.10 --offline --locked
uv run --offline --locked python --version
```

Check that all files pass verification and the last command prints `Python 3.10.x`. Use `uv run` to select the project's `.venv` even when plain `python` still runs 2.7.18.

**3. Run a small CPU experiment.** In each new terminal, enter the extracted `ML_TabICL` directory and repeat both exports.

```bash
export TABICL_MODEL_PATH="$PWD/models/tabicl-classifier-v2-20260212.ckpt"
export HF_HUB_OFFLINE=1
uv run --offline --locked run_experiment.py --offline --device cpu \
  --n-train 500 --n-oot 500 --n-jobs 2 --n-estimators 1
```

Open `artifacts/report.md` to check the results. The first `--offline` keeps uv offline. The second disables model downloads.

For local data matching the project schema, run

```bash
uv run --offline --locked run_experiment.py --offline --device cpu --input-path /path/to/data.parquet --output-dir artifacts/local
```

Use the bundled sample data for benchmarks. Avoid --overwrite-data and --download-only. The package includes [jingang/TabICL](https://huggingface.co/jingang/TabICL) weights, the TabICL license in models/ and third-party license files within the wheels.
