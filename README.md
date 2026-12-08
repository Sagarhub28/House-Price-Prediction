# House Price Prediction Using Machine Learning

An end-to-end educational regression project using the supplied 300-row `house_prices.csv` dataset. It includes preprocessing, comparison of three regression algorithms, evaluation, feature interpretation, model persistence, a Streamlit prediction interface, a FastAPI endpoint and automated tests.

## Dataset
- 300 records, 8 columns.
- Predictors: Area, Bedrooms, Bathrooms, Age, Location, Property_Type.
- Target: Price.
- `Property_ID` is excluded from model training.
- The supplied dataset has no missing values at initial inspection.
- The source does not specify the unit of Area; this project deliberately avoids assuming square feet or square metres.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python -m src.model_training
python -m src.evaluation
pytest -q
streamlit run app/streamlit_app.py
```

Run the REST API separately:

```bash
uvicorn app.api:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Project structure

```text
data/       supplied CSV dataset
notebooks/  EDA and modeling notebook
src/        preprocessing, training, evaluation, inference
models/     serialized pipeline, metrics, metadata, importance
app/        Streamlit UI and FastAPI service
tests/      input validation tests
docs/       data dictionary, methodology, API reference
scripts/    convenience training script
```

## Algorithms and evaluation
The project compares Linear Regression, Decision Tree Regressor and Random Forest Regressor. Model selection uses mean 5-fold CV R² on training data. The final hold-out metrics include MAE, RMSE and R². Run training to generate `models/model_metrics.json` and evaluation to generate permutation feature importance outputs.

## Model versioning
Each training run saves a timestamped model version in `models/model_metadata.json`. The fitted preprocessing and estimator are persisted together in a single Joblib pipeline.

## Important caveats
This small dataset is suitable for a learning demonstration, not a production valuation service. No claim of real-world accuracy should be made without a representative external test set. The area unit, market location, sampling design and collection date are not documented. The displayed residual range is an empirical error range, not a formal confidence interval.

## Submission checklist
- [x] Business problem and objective
- [x] Dataset and data dictionary
- [x] Modular preprocessing and training code
- [x] Three model implementations and comparison
- [x] Multiple evaluation metrics and cross-validation
- [x] Permutation feature importance report generation
- [x] Model serialization and metadata versioning
- [x] Streamlit prediction interface
- [x] FastAPI prediction endpoint
- [x] Input validation and error handling
- [x] Unit tests
- [x] Setup, methodology and API documentation
- [x ] Add screenshots after running the application locally
- [ x] Push repository to your GitHub account

## Disclaimer
Educational project only. Predictions are estimates learned from the supplied sample and are not appraisals or financial advice.
