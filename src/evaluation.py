import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from .config import DATA_PATH, MODEL_PATH, MODEL_DIR
from .preprocessing import load_data, split_features_target
from .inference import load_artifacts

def create_evaluation_outputs():
    df = load_data(DATA_PATH)
    X, y = split_features_target(df)
    model, metadata = load_artifacts()
    # Hold-out split recreated with same seed as training for a consistent report.
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=42)
    perm = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=42,
                                  scoring="r2")
    importance = pd.DataFrame({"feature": X.columns, "importance_mean": perm.importances_mean,
                               "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
    importance.to_csv(MODEL_DIR / "permutation_importance.csv", index=False)
    ax = importance.sort_values("importance_mean").plot.barh(x="feature", y="importance_mean", legend=False)
    ax.set_xlabel("Decrease in R² after permutation")
    ax.set_title("Permutation Feature Importance")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "feature_importance.png", dpi=160)
    plt.close()
    return importance

if __name__ == "__main__":
    print(create_evaluation_outputs().to_string(index=False))
