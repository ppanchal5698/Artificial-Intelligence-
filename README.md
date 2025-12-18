## Customer Churn Prediction (ANN) — Streamlit App

Predicts **bank customer churn probability** using a trained **Keras ANN** plus saved preprocessing artifacts (OneHotEncoder, LabelEncoder, StandardScaler).

- **UI**: Streamlit form (`main.py`)
- **Core inference**: `src/models/predictor.py`
- **Artifacts**: `models/ann_model.keras` + `models/joblib/*.joblib`

---

## What you get

- **Real-time churn probability** (0–1) and a boolean prediction
- **Input validation** with numeric ranges and required fields
- **Docker-ready** image + `docker-compose.yml`
- **Tests** for validators + predictor behavior

---

## Quickstart (recommended: uv)

### Prereqs

- Python **>= 3.10**
- (Recommended) `uv` (`pyproject.toml` + `uv.lock`)

### Install

```bash
uv sync
```

### Run the app

```bash
uv run streamlit run main.py
```

Then open `http://localhost:8501`.

---

## Quickstart (pip)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
streamlit run main.py
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
streamlit run main.py
```

---

## Inputs (exact schema)

`ChurnPredictor.predict()` expects a dict with the following keys:

- **credit_score**: number in \([300, 900]\)
- **geography**: string (must match encoder categories; typically France/Germany/Spain)
- **gender**: string (must match encoder classes; typically Male/Female)
- **age**: number in \([18, 100]\)
- **tenure**: number in \([0, 10]\)
- **balance**: number in \([0, 1_000_000]\)
- **num_of_products**: number in \([1, 5]\)
- **has_cr_card**: bool (or 0/1)
- **is_active_member**: bool (or 0/1)
- **estimated_salary**: number in \([0, 1_000_000]\)

The app returns:

- **churn_probability**: float in \([0.0, 1.0]\)
- **will_churn**: `True` if `churn_probability >= 0.5` (fixed threshold)

---

## Programmatic usage (Python)

```python
from src.models.predictor import ChurnPredictor

predictor = ChurnPredictor()

inputs = {
    "credit_score": 619,
    "geography": "France",
    "gender": "Male",
    "age": 42,
    "tenure": 2,
    "balance": 85000.0,
    "num_of_products": 1,
    "has_cr_card": True,
    "is_active_member": True,
    "estimated_salary": 50000.0,
}

prob, will_churn = predictor.predict(inputs)
print(prob, will_churn)
```

---

## Configuration

Environment variables supported by `src/config.py`:

- **LOG_LEVEL**: `DEBUG|INFO|WARNING|ERROR|CRITICAL` (default `INFO`)
- **MODEL_PATH**: path to `ann_model.keras`
- **GEO_ENCODER_PATH**: path to `geography_one_hot_encoder.joblib`
- **GENDER_ENCODER_PATH**: path to `gender_label_encoder.joblib`
- **SCALER_PATH**: path to `scaler.joblib`

Linux/macOS:

```bash
export LOG_LEVEL=DEBUG
export MODEL_PATH=/absolute/path/to/ann_model.keras
streamlit run main.py
```

Windows PowerShell (current session):

```powershell
$env:LOG_LEVEL="DEBUG"
$env:MODEL_PATH="W:\Projects\Python\ann-classifier\models\ann_model.keras"
streamlit run main.py
```

---

## Docker

### docker-compose (recommended)

```bash
docker-compose up --build
```

App will be at `http://localhost:8501`.

### Make targets

```bash
make docker-build
make docker-run
make docker-logs
make docker-stop
```

---

## Development

### Install dev dependencies

```bash
uv sync --extra dev
```

### Run tests

```bash
pytest
```

With coverage:

```bash
make test-cov
```

### Lint / format / type-check

```bash
make lint
make format
make type-check
```

---

## Project layout

```
ann-classifier/
├── main.py                    # Streamlit UI
├── src/
│   ├── config.py              # Paths, constraints, threshold
│   ├── models/predictor.py    # Load artifacts + preprocess + predict
│   └── utils/
│       ├── logger.py          # Logger setup
│       └── validators.py      # Input + feature-array validation
├── models/
│   ├── ann_model.keras
│   └── joblib/
│       ├── geography_one_hot_encoder.joblib
│       ├── gender_label_encoder.joblib
│       └── scaler.joblib
├── notebooks/                 # Training + exploration
├── data/                      # Dataset used during training
└── tests/
```

---

## Notes / troubleshooting

- **“Model files not found”**: ensure `models/ann_model.keras` and the joblib files exist (or override paths via env vars).
- **Geography/Gender values**: must match the fitted encoders. In the Streamlit UI, choices come directly from the encoders, so you can’t pick invalid values there.

---

## License

Proprietary / internal by default. Replace this section if you want an OSS license.
