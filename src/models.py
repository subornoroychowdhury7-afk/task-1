"""Multi-framework regression models (scikit-learn, optional XGBoost, LightGBM, PyTorch, TensorFlow/Keras)
plus Two-Stage Hurdle modeling, row & group-aware 95% Bootstrap CIs, and slice-based evaluation."""

from __future__ import annotations

import copy
import importlib.util
import random
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    TensorDataset = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    from lightgbm import LGBMRegressor

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover
    LGBMRegressor = None  # type: ignore[assignment]
    HAS_LIGHTGBM = False

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    XGBRegressor = None  # type: ignore[assignment]
    HAS_XGBOOST = False

HAS_TENSORFLOW = (
    importlib.util.find_spec("tensorflow") is not None
    and importlib.util.find_spec("keras") is not None
)


def get_available_frameworks() -> dict[str, bool]:
    """Return runtime availability flags for optional ML/DL frameworks."""
    return {
        "scikit-learn": True,
        "xgboost": HAS_XGBOOST,
        "lightgbm": HAS_LIGHTGBM,
        "pytorch": HAS_TORCH,
        "tensorflow": HAS_TENSORFLOW,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int | None = None,
    include_adj_r2: bool = False,
) -> dict[str, float]:
    """Compute regression metrics: MSE, RMSE, MAE, MedAE, R2, and Adjusted R2 (linear models only)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    n = len(y_true)
    if include_adj_r2 and n_features is not None and n > n_features + 1:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1)
    else:
        adj_r2 = float("nan")

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "medae": medae,
        "r2": r2,
        "adj_r2": float(adj_r2),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    groups: np.ndarray | pd.Series | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile bootstrap confidence intervals for RMSE, MAE, and R2.

    When `groups` is provided (e.g., `Restaurant Name` or `(Country Code, City)`),
    resamples entire clusters with replacement (group-aware block bootstrap) so
    correlated outlets belonging to the same chain or city are not treated as independent.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    cluster_indices: list[np.ndarray] | None = None
    if groups is not None:
        group_series = pd.Series(np.asarray(groups, dtype=object))
        _, inverse = np.unique(group_series.astype(str), return_inverse=True)
        order = np.argsort(inverse, kind="mergesort")
        sorted_inv = inverse[order]
        split_points = np.flatnonzero(np.diff(sorted_inv)) + 1
        cluster_indices = np.split(order, split_points)
        n_clusters = len(cluster_indices)

    rmse_samples = np.empty(n_boot, dtype=float)
    mae_samples = np.empty(n_boot, dtype=float)
    r2_samples = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        if cluster_indices is not None:
            sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([cluster_indices[c] for c in sampled_clusters])
        else:
            idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        err = yt - yp
        mse_b = float(np.mean(err ** 2))
        rmse_samples[b] = np.sqrt(mse_b)
        mae_samples[b] = float(np.mean(np.abs(err)))
        denom = float(np.sum((yt - np.mean(yt)) ** 2))
        r2_samples[b] = 1.0 - float(np.sum(err ** 2)) / denom if denom > 0 else 0.0

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "rmse_ci95": _ci(rmse_samples),
        "mae_ci95": _ci(mae_samples),
        "r2_ci95": _ci(r2_samples),
    }


if HAS_TORCH:
    class _ResidualMLP(nn.Module):
        """Tabular Residual MLP with LayerNorm, SiLU activations, and Dropout."""

        def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.15) -> None:
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.block1 = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.act = nn.SiLU()
            self.head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.input_proj(x)
            h = self.act(h + self.block1(h))
            return self.head(h).squeeze(-1)
else:  # pragma: no cover
    _ResidualMLP = None  # type: ignore[assignment,misc]


class PyTorchTabularRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch Tabular Residual MLP regressor with Early Stopping."""

    def __init__(
        self,
        hidden_dim: int = 192,
        dropout: float = 0.10,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 180,
        patience: int = 20,
        clip_min: float = 0.0,
        clip_max: float = 4.9,
        random_state: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: tuple[pd.DataFrame | np.ndarray, pd.Series | np.ndarray] | None = None,
        use_validation: bool = True,
    ) -> "PyTorchTabularRegressor":
        if not HAS_TORCH:
            raise ImportError(
                "PyTorch is required for PyTorchTabularRegressor. "
                "Install training dependencies with: pip install -r requirements.txt"
            )

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        if eval_set is not None:
            X_tr, y_tr = X_arr, y_arr
            X_val = np.asarray(eval_set[0], dtype=np.float32)
            y_val = np.asarray(eval_set[1], dtype=np.float32)
            has_val = True
        elif use_validation:
            rng = np.random.default_rng(self.random_state)
            idx = rng.permutation(len(X_arr))
            n_val = max(1, int(0.15 * len(X_arr)))
            val_idx, tr_idx = idx[:n_val], idx[n_val:]
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_val, y_val = X_arr[val_idx], y_arr[val_idx]
            has_val = True
        else:
            X_tr, y_tr = X_arr, y_arr
            X_val, y_val = None, None
            has_val = False

        self.model_ = _ResidualMLP(X_arr.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs)
        criterion = nn.MSELoss()

        dl_generator = torch.Generator()
        dl_generator.manual_seed(self.random_state)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=self.batch_size,
            shuffle=True,
            generator=dl_generator,
        )
        X_val_t = torch.from_numpy(X_val) if has_val else None
        y_val_t = torch.from_numpy(y_val) if has_val else None

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model_.state_dict())
        wait = 0
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

        for _epoch in range(self.max_epochs):
            self.model_.train()
            batch_losses = []
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self.model_(xb)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.0)
                optimizer.step()
                batch_losses.append(float(loss.item()))
            scheduler.step()

            self.history_["train_loss"].append(float(np.mean(batch_losses)))

            if has_val:
                self.model_.eval()
                with torch.no_grad():
                    val_pred = self.model_(X_val_t)
                    val_loss = float(criterion(val_pred, y_val_t).item())

                self.history_["val_loss"].append(val_loss)

                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = copy.deepcopy(self.model_.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(self.model_.state_dict())

        self.model_.load_state_dict(best_state)
        self.best_val_loss_ = best_val_loss if has_val else float("nan")
        self.reproducibility_info_ = {
            "seed": self.random_state,
            "n_train_rows": int(len(X_tr)),
            "dataloader_generator_seeded": True,
            "deterministic_algorithms": True,
            "cudnn_deterministic": bool(getattr(getattr(torch.backends, "cudnn", None), "deterministic", False)),
        }
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not HAS_TORCH:
            raise ImportError("PyTorch is required to run predictions with PyTorchTabularRegressor.")
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            preds = self.model_(X_t).cpu().numpy().astype(float)
        return np.clip(preds, self.clip_min, self.clip_max)


class KerasTabularRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible TensorFlow/Keras MLP regressor with BatchNorm, Dropout, and EarlyStopping."""

    def __init__(
        self,
        hidden_units: tuple[int, ...] = (192, 96, 48),
        dropout: float = 0.10,
        lr: float = 1.5e-3,
        batch_size: int = 64,
        max_epochs: int = 180,
        patience: int = 20,
        clip_min: float = 0.0,
        clip_max: float = 4.9,
        random_state: int = 42,
    ) -> None:
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: tuple[pd.DataFrame | np.ndarray, pd.Series | np.ndarray] | None = None,
        use_validation: bool = True,
    ) -> "KerasTabularRegressor":
        try:
            import tensorflow as tf
            import keras
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "TensorFlow and Keras are required for KerasTabularRegressor. "
                "Install training dependencies with: pip install -r requirements.txt"
            ) from exc

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        keras.utils.set_random_seed(self.random_state)
        op_determinism_enabled = False
        try:
            tf.config.experimental.enable_op_determinism()
            op_determinism_enabled = True
        except Exception:
            op_determinism_enabled = False

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        inputs = keras.Input(shape=(X_arr.shape[1],))
        x = inputs
        for units in self.hidden_units:
            x = keras.layers.Dense(units, kernel_regularizer=keras.regularizers.l2(1e-4))(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation("swish")(x)
            if self.dropout > 0:
                x = keras.layers.Dropout(self.dropout)(x)
        outputs = keras.layers.Dense(1)(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss="mse",
            metrics=["mae"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=self.patience, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=max(4, self.patience // 3), min_lr=1e-5
            ),
        ]

        if eval_set is not None:
            val_data = (np.asarray(eval_set[0], dtype=np.float32), np.asarray(eval_set[1], dtype=np.float32))
            hist = model.fit(
                X_arr,
                y_arr,
                validation_data=val_data,
                epochs=self.max_epochs,
                batch_size=self.batch_size,
                callbacks=callbacks,
                shuffle=True,
                verbose=0,
            )
        elif use_validation:
            hist = model.fit(
                X_arr,
                y_arr,
                validation_split=0.15,
                epochs=self.max_epochs,
                batch_size=self.batch_size,
                callbacks=callbacks,
                shuffle=True,
                verbose=0,
            )
        else:
            hist = model.fit(
                X_arr,
                y_arr,
                validation_split=0.0,
                epochs=self.max_epochs,
                batch_size=self.batch_size,
                shuffle=True,
                verbose=0,
            )

        self.model_ = model
        self.history_ = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self.reproducibility_info_ = {
            "seed": self.random_state,
            "n_train_rows": int(len(X_arr)) if (eval_set is not None or not use_validation) else int(len(X_arr) - int(0.15 * len(X_arr))),
            "keras_random_seed_set": True,
            "tf_op_determinism_enabled": op_determinism_enabled,
        }
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        preds = self.model_.predict(X_arr, verbose=0).ravel().astype(float)
        return np.clip(preds, self.clip_min, self.clip_max)


class TwoStageHurdleRegressor(BaseEstimator, RegressorMixin):
    """Domain-aware Two-Stage Hurdle Regressor for zero-inflated restaurant ratings.

    Stage 1: Estimates P(Aggregate rating > 0) (separating unrated vs rated regime).
    Stage 2: Estimates E[Aggregate rating | Aggregate rating > 0] on rated training rows only.
    Prediction: P(is_rated) * E[rating | is_rated].
    """

    def __init__(self, random_state: int = 42, reg_n_estimators: int | None = None) -> None:
        self.random_state = random_state
        self.reg_n_estimators = reg_n_estimators

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        eval_set: tuple[pd.DataFrame | np.ndarray, pd.Series | np.ndarray] | None = None,
    ) -> "TwoStageHurdleRegressor":
        if not HAS_XGBOOST:
            raise ImportError(
                "xgboost is required for TwoStageHurdleRegressor. "
                "Install dependencies with: pip install -r requirements-inference.txt"
            )

        y_arr = np.asarray(y, dtype=float)
        is_rated = (y_arr > 0).astype(int)

        self.clf_ = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            random_state=self.random_state,
        )
        self.clf_.fit(X, is_rated)

        rated_mask = y_arr > 0
        n_est = self.reg_n_estimators if self.reg_n_estimators is not None else 800
        self.reg_ = XGBRegressor(
            n_estimators=n_est,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            min_child_weight=5,
            random_state=self.random_state,
            n_jobs=-1,
            early_stopping_rounds=40 if (eval_set is not None and self.reg_n_estimators is None) else None,
        )
        if eval_set is not None and self.reg_n_estimators is None:
            X_val, y_val = eval_set
            y_val_arr = np.asarray(y_val, dtype=float)
            val_rated = y_val_arr > 0
            if isinstance(X_val, pd.DataFrame):
                X_tr_r = X.iloc[rated_mask] if isinstance(X, pd.DataFrame) else X[rated_mask]
                X_va_r = X_val.iloc[val_rated]
            else:
                X_tr_r = X[rated_mask]
                X_va_r = X_val[val_rated]
            self.reg_.fit(
                X_tr_r,
                y_arr[rated_mask],
                eval_set=[(X_va_r, y_val_arr[val_rated])],
                verbose=False,
            )
        else:
            X_tr_r = X.iloc[rated_mask] if isinstance(X, pd.DataFrame) else X[rated_mask]
            self.reg_.fit(X_tr_r, y_arr[rated_mask])

        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        p_rated = self.clf_.predict_proba(X)[:, 1]
        rated_pred = np.clip(self.reg_.predict(X), 1.8, 4.9)
        return np.clip(p_rated * rated_pred, 0.0, 4.9)


def build_model_zoo(
    random_state: int = 42,
    clip_min: float = 0.0,
    clip_max: float = 4.9,
    include_xgb: bool | None = None,
    include_lgbm: bool | None = None,
    include_torch: bool | None = None,
    include_keras: bool | None = None,
    include_hurdle: bool | None = None,
) -> dict[str, Any]:
    """Instantiate regression models across scikit-learn and any available optional ML/DL frameworks."""
    use_xgb = HAS_XGBOOST if include_xgb is None else include_xgb
    use_lgbm = HAS_LIGHTGBM if include_lgbm is None else include_lgbm
    use_torch = HAS_TORCH if include_torch is None else include_torch
    use_keras = HAS_TENSORFLOW if include_keras is None else include_keras
    use_hurdle = HAS_XGBOOST if include_hurdle is None else include_hurdle

    models: dict[str, Any] = {
        "Naive Mean Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression (CV)": RidgeCV(alphas=np.logspace(-2, 3, 25)),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=7, min_samples_leaf=20, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=random_state,
        ),
    }
    if use_xgb:
        if not HAS_XGBOOST:
            raise ImportError("xgboost is requested but not installed.")
        models["XGBoost"] = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            min_child_weight=5,
            early_stopping_rounds=40,
            random_state=random_state,
            n_jobs=-1,
        )
    if use_lgbm:
        if not HAS_LIGHTGBM:
            raise ImportError("lightgbm is requested but not installed.")
        models["LightGBM"] = LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            min_child_samples=20,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    if use_torch:
        if not HAS_TORCH:
            raise ImportError("torch is requested but not installed.")
        models["PyTorch Residual MLP"] = PyTorchTabularRegressor(
            hidden_dim=192,
            dropout=0.10,
            lr=1.5e-3,
            batch_size=64,
            max_epochs=180,
            patience=20,
            clip_min=clip_min,
            clip_max=clip_max,
            random_state=random_state,
        )
    if use_keras:
        if not HAS_TENSORFLOW:
            raise ImportError("tensorflow/keras is requested but not installed.")
        models["TensorFlow/Keras MLP"] = KerasTabularRegressor(
            hidden_units=(192, 96, 48),
            dropout=0.10,
            lr=1.5e-3,
            batch_size=64,
            max_epochs=180,
            patience=20,
            clip_min=clip_min,
            clip_max=clip_max,
            random_state=random_state,
        )
    if use_hurdle:
        if not HAS_XGBOOST:
            raise ImportError("xgboost is required for Two-Stage Hurdle (XGB) but not installed.")
        models["Two-Stage Hurdle (XGB)"] = TwoStageHurdleRegressor(random_state=random_state)
    return models
