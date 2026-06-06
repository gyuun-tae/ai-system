from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

X_train = pd.read_csv(DATA_DIR / "C_plus_current_algae_X_train.csv")
y_train = pd.read_csv(DATA_DIR / "C_plus_current_algae_y_train.csv").iloc[:, 0]
X_test = pd.read_csv(DATA_DIR / "C_plus_current_algae_X_test.csv")
y_test = pd.read_csv(DATA_DIR / "C_plus_current_algae_y_test.csv").iloc[:, 0]

model = ExtraTreesRegressor(
    n_estimators=300,
    min_samples_leaf=2,
    max_features=0.75,
    random_state=42,
    n_jobs=-1,
)
X_train = X_train.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
X_test = X_test.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

# final_preprocessing.ipynb와 동일하게 train 중앙값을 저장하고 train/test에 적용
numeric_medians = X_train.median(numeric_only=True)
X_train = X_train.fillna(numeric_medians).fillna(0)
X_test = X_test.fillna(numeric_medians).fillna(0)
y_train = pd.to_numeric(y_train, errors="coerce").fillna(0)
y_test = pd.to_numeric(y_test, errors="coerce").fillna(0)

model.fit(X_train, y_train)

pred_log = np.clip(model.predict(X_test), 0, None)
metrics = {
    "model": "ExtraTreesRegressor",
    "target": "target_유해남조류세포수_7일후_log1p",
    "n_train": len(X_train),
    "n_test": len(X_test),
    "n_features": X_train.shape[1],
    "mae_log": float(mean_absolute_error(y_test, pred_log)),
    "rmse_log": float(mean_squared_error(y_test, pred_log) ** 0.5),
    "r2_log": float(r2_score(y_test, pred_log)),
    "mae_cells": float(mean_absolute_error(np.expm1(y_test), np.expm1(pred_log))),
    "median_ae_cells": float(np.median(np.abs(np.expm1(y_test) - np.expm1(pred_log)))),
}

joblib.dump(model, MODEL_DIR / "algae_extra_trees.joblib", compress=3)
(MODEL_DIR / "feature_columns.json").write_text(
    json.dumps(list(X_train.columns), ensure_ascii=False, indent=2), encoding="utf-8"
)
(MODEL_DIR / "numeric_medians.json").write_text(
    json.dumps({k: float(v) for k, v in numeric_medians.items() if pd.notna(v)}, ensure_ascii=False, indent=2), encoding="utf-8"
)
(MODEL_DIR / "metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(json.dumps(metrics, ensure_ascii=False, indent=2))
