from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

MODEL_NAME = "lgbm"

@dataclass(frozen=True)
class CVConfig:
    seed: int = 42
    n_splits: int = 5
    target_col: str = "target"
    id_col: str = "customerID"
    drop_cols: tuple[str, ...] = ()
    sub_id_col: str = "customerID"
    sub_target_col: str = "Good_Bad_flag"

def build_model(model_name: str, seed: int = 42):
    name = model_name.lower()
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_estimators=1500, verbose=-1)
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", learning_rate=0.03, max_depth=5, min_child_weight=10, subsample=0.8, colsample_bytree=0.8, tree_method="hist", enable_categorical=True, random_state=seed, n_estimators=1500, early_stopping_rounds=50, n_jobs=-1)
    if name == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(loss_function="Logloss", eval_metric="Logloss", learning_rate=0.03, depth=6, random_seed=seed, iterations=1500, verbose=0)
    raise ValueError(f"Unsupported model_name: {model_name}")

def fit_predict_fold(model, model_name, X_tr, y_tr, X_va, y_va, X_te, cat_cols):
    name = model_name.lower()
    if name == "lgbm":
        import lightgbm as lgb
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iter = getattr(model, "best_iteration_", None)
    elif name == "xgb":
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        best_iter = getattr(model, "best_iteration", None)
    elif name == "cat":
        model.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        best_iter = model.get_best_iteration()
    else:
        model.fit(X_tr, y_tr)
        best_iter = None
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1], best_iter

def best_misclass_threshold(y_true: np.ndarray, probs: np.ndarray):
    grid = np.linspace(0.2, 0.8, 241)
    errs = [np.mean((probs >= t).astype(int) != y_true) for t in grid]
    idx = int(np.argmin(errs))
    return float(grid[idx]), float(errs[idx])

def _default_align_categoricals(X_tr, X_va, X_te, model_name: str):
    cat_cols = X_tr.select_dtypes(include=["object", "category"]).columns.tolist()
    if model_name.lower() == "cat":
        for df in (X_tr, X_va, X_te):
            for c in cat_cols:
                df[c] = df[c].astype(str)
    return X_tr, X_va, X_te, cat_cols

def run_cv(train_df, test_df, model_name=MODEL_NAME, config=CVConfig(), prepare_features=lambda df: df.copy(), map_target=lambda s: s.astype(int).to_numpy(), align_categoricals=_default_align_categoricals):
    train_feat = prepare_features(train_df)
    test_feat = prepare_features(test_df)
    y = np.asarray(map_target(train_feat[config.target_col]))
    drop_set = set(config.drop_cols) | {config.target_col}
    feature_cols = [c for c in train_feat.columns if c in test_feat.columns and c not in drop_set]
    skf = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.seed)
    oof_probs = np.zeros(len(train_feat), dtype=float)
    test_probs_folds = np.zeros((config.n_splits, len(test_feat)), dtype=float)
    fold_rows, models = [], []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_feat, y), start=1):
        X_tr = train_feat.iloc[tr_idx][feature_cols].copy()
        X_va = train_feat.iloc[va_idx][feature_cols].copy()
        X_te = test_feat[feature_cols].copy()
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr, X_va, X_te, cat_cols = align_categoricals(X_tr, X_va, X_te, model_name)
        model = build_model(model_name, seed=config.seed + fold)
        va_probs, te_probs, best_iter = fit_predict_fold(model, model_name, X_tr, y_tr, X_va, y_va, X_te, cat_cols)
        oof_probs[va_idx] = va_probs
        test_probs_folds[fold - 1] = te_probs
        models.append(model)
        fold_rows.append({"fold": fold, "best_iter": best_iter, "auc": round(roc_auc_score(y_va, va_probs), 4), "logloss": round(log_loss(y_va, va_probs), 4), "err@0.5": round(float(np.mean((va_probs >= 0.5).astype(int) != y_va)), 4)})
    test_probs = test_probs_folds.mean(axis=0)
    oof_auc = roc_auc_score(y, oof_probs)
    oof_ll = log_loss(y, oof_probs)
    majority_class = int(np.round(np.mean(y)))
    majority_err = float(np.mean(majority_class != y))
    err_05 = float(np.mean((oof_probs >= 0.5).astype(int) != y))
    best_thr, best_err = best_misclass_threshold(y, oof_probs)
    oof_preds = (oof_probs >= best_thr).astype(int)
    print(pd.DataFrame(fold_rows).to_string(index=False))
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    test_preds = (test_probs >= best_thr).astype(int)
    pd.DataFrame({config.sub_id_col: test_df[config.id_col].values, config.sub_target_col: test_preds}).to_csv(out_dir / f"submission_{model_name}.csv", index=False)
    pd.DataFrame({config.id_col: train_df[config.id_col].values, config.target_col: y, "oof_prob": oof_probs, "oof_pred": oof_preds}).to_csv(out_dir / f"oof_{model_name}.csv", index=False)
    metrics = {"model": model_name, "n_features": len(feature_cols), "oof_auc": round(float(oof_auc), 6), "oof_logloss": round(float(oof_ll), 6), "majority_error": round(majority_err, 6), "error_at_0_5": round(err_05, 6), "best_threshold": round(best_thr, 4), "oof_misclass_error": round(best_err, 6), "test_positive_rate": round(float(np.mean(test_preds)), 6)}
    (out_dir / f"metrics_{model_name}.json").write_text(json.dumps(metrics, indent=2))
    return oof_probs, test_probs, metrics, models
