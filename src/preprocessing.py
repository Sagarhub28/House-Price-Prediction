import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURES, TARGET, ID_COLUMN

REQUIRED_COLUMNS = [ID_COLUMN, *FEATURES, TARGET]

def load_data(path):
    df = pd.read_csv(path)
    validate_dataset(df)
    return df

def validate_dataset(df):
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset is empty.")
    if df[TARGET].isna().any():
        raise ValueError("Target column Price contains missing values.")
    if (pd.to_numeric(df[TARGET], errors="coerce") <= 0).any():
        raise ValueError("Price values must be positive numeric values.")
    return True

def split_features_target(df):
    validate_dataset(df)
    X = df[FEATURES].copy()  # Property_ID is intentionally excluded.
    y = pd.to_numeric(df[TARGET], errors="raise").copy()
    return X, y

def build_preprocessor():
    numeric = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
