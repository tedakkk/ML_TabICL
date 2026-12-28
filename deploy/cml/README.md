# Offline CML installation with uv

Download [ML_TabICL_CML_uv_py310.tar](https://github.com/tedakkk/ML_TabICL/releases/download/cml-uv-v1/ML_TabICL_CML_uv_py310.tar) on a connected machine and transfer it to CML. GitHub's source ZIP lacks the wheels and checkpoint.

Use a fresh writable directory on Linux x86_64 with glibc 2.27 or later, uv and an installed CPython 3.10. The bundle includes runtime dependencies only. It uses the local wheels directory, disables indexes and Python downloads, and keeps the environment in .venv.

```bash
tar -xf ML_TabICL_CML_uv_py310.tar
cd ML_TabICL
sha256sum -c SHA256SUMS
uv sync --offline --locked
export TABICL_MODEL_PATH="$PWD/models/tabicl-classifier-v2-20260212.ckpt"
export HF_HUB_OFFLINE=1
uv run --offline --locked run_experiment.py --offline --device cpu --n-train 500 --n-oot 500 --n-jobs 2 --n-estimators 1
```

Check artifacts/report.md. In a new terminal, repeat the two exports before running experiments. The first --offline controls uv and the second disables model downloads. For local data matching the project schema, run

```bash
uv run --offline --locked run_experiment.py --offline --device cpu --input-path /path/to/data.parquet --output-dir artifacts/local
```

Use the bundled sample data for benchmarks. Avoid --overwrite-data and --download-only. The package includes [jingang/TabICL](https://huggingface.co/jingang/TabICL) weights, the TabICL license in models/ and third-party license files within the wheels.
