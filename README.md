# Mini Production ML System

A fraud-detection ML project with reproducible synthetic input, training,
evaluation, drift monitoring, and FastAPI inference.

## Data and artifacts

The project does not redistribute the original credit-card CSV or trained model
artifacts. To create a deterministic development dataset manually:

```powershell
python data\generate_transactions.py --rows 50000 --fraud-rate 0.005 --seed 42
```

The generator writes `data/creditcard.csv` with `Time`, `Amount`, `V1`-`V28`,
and `Class` columns and a fraud prevalence below 1%. `run_all.ps1` generates
this dataset automatically if it is missing or is an unresolved Git LFS pointer.
Generated CSVs and training artifacts are excluded by `.gitignore`.

The report's recorded evaluation metrics were produced from a local
284,807-row credit-card dataset that is not included in this repository. A fresh
run using synthetic data is for reproducibility and will produce different
metrics.

## Installation

```powershell
conda create -n mini-production-ml python=3.11.18
conda activate mini-production-ml
python -m pip install -r requirements.txt
```

## Run the full pipeline

```powershell
conda activate mini-production-ml
Set-Location -LiteralPath "C:\path\to\mini-production-ml-system"
.\run_all.ps1
```

The script trains and evaluates the models, benchmarks the API, runs tests, and
writes batch predictions to `data/predictions.csv`. To start the API after those
steps, run `.\run_all.ps1 -StartApi`; it stays in the foreground until stopped
with Ctrl+C. PowerShell shows the active pipeline step; Python training,
evaluation, drift checks, data generation, API benchmarking, and batch
prediction display progress bars while their work is underway.
