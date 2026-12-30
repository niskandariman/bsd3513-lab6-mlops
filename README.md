# BSD3513 Lab 6: MLOps web app

A Streamlit web app and a FastAPI service that estimate hourly carbon monoxide (CO) from low-cost gas
sensors. The same code trains regression, classification and clustering models on any CSV or Excel file
with at least 100 rows.

The lecturer's starter project was not in the course files used here, so this project was built to the
same file names and commands as the lab sheet.

## Set up

Python 3.11 or newer.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Run

| Step | Command |
|---|---|
| Web app | `streamlit run Home.py` |
| Train every model and save the best by cross-validation | `python -m mlops_lab.train_custom regression data/air_quality.csv --target "CO(GT)"` |
| Train and save the model used in the report | add `--model gradient_boosting` to the command above |
| MLflow history | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| API, documentation at http://localhost:8000/docs | `uvicorn api.main:app --reload` |
| API and web app in Docker | `docker compose up --build` then `docker compose ps` |
| Tests and lint | `pytest` and `ruff check .` |

## How it fits together

- `mlops_lab/modeling.py` trains, evaluates, saves and uses models. The web app and the API share it.
- `models/custom_regression.joblib` holds the fitted preprocessing, the model and its metadata.
- With `API_URL` set (Docker), the web app sends predictions to the API. Without it (Streamlit Community
  Cloud), the web app loads the model file itself.
- `.github/workflows/ci.yml` lints, tests, builds the containers and checks one valid and one invalid request.

## Deploy to Streamlit Community Cloud

Choose this repository, set the main file to `Home.py`, and pick Python 3.11 under Advanced settings.

## Data

[UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality) by S. De Vito, CC BY 4.0.
`scripts/prepare_air_quality.py` makes `data/air_quality.csv` from the original file. It replaces the
missing-value code -200 and drops rows without a CO or sensor reading. It contains no personal data.

`.joblib` files can run code when loaded, so load only models you trained yourself.
