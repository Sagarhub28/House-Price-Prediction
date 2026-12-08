import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from .config import DATA_PATH, MODEL_DIR, MODEL_PATH, METADATA_PATH, METRICS_PATH, RANDOM_STATE, TARGET, FEATURES
from .preprocessing import load_data, split_features_target, build_preprocessor

def regression_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }

def train(data_path=DATA_PATH):
    df = load_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )
    estimators = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.9,
                                               random_state=RANDOM_STATE, n_jobs=-1),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, estimator in estimators.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=None)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            **regression_metrics(y_test, pred),
            "cv_r2_mean": float(cv_scores.mean()),
            "cv_r2_std": float(cv_scores.std()),
        }
        fitted[name] = pipe
    # Select by mean cross-validation R², not by test-set performance.
    best_name = max(results, key=lambda n: results[n]["cv_r2_mean"])
    best_model = fitted[best_name]
    test_predictions = best_model.predict(X_test)
    residuals = y_test.to_numpy() - test_predictions
    # Empirical residual interval; not a calibrated probabilistic prediction interval.
    lower_q, upper_q = np.quantile(residuals, [0.05, 0.95])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    metadata = {
        "model_version": datetime.now(timezone.utc).strftime("1.0.%Y%m%d%H%M%S"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_name,
        "target": TARGET,
        "features": FEATURES,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "data_file": "data/house_prices.csv",
        "residual_interval_90": {"lower_offset": float(lower_q), "upper_offset": float(upper_q)},
        "note": "Offsets are empirical test residual quantiles, not guaranteed or calibrated confidence bounds."
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    return results, best_name, metadata

if __name__ == "__main__":
    results, best, meta = train()
    print(json.dumps({"selected_model": best, "metrics": results, "metadata": meta}, indent=2))
