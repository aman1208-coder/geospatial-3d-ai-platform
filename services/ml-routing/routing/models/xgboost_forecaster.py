"""Reproducible XGBoost pipeline predicting segment `eta_multiplier` (+15m) and hazard risk."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from routing.data.schema import XGBOOST_TABULAR_FEATURES


@dataclass(frozen=True)
class XGBoostHyperparameters:
    n_estimators: int = 180
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_alpha: float = 0.05
    reg_lambda: float = 1.5
    early_stopping_rounds: int = 15
    seed: int = 42
    cpu_threads: int = 2


def compute_segment_hazard_risk(
    tabular_df: pd.DataFrame,
    predicted_eta_multiplier: np.ndarray,
) -> np.ndarray:
    """
    Compute bounded deterministic segment hazard risk in `[0.0, 1.0]` combining predicted
    congestion delay severity with aggregated non-personal Phase 3 CV road-hazard ratios.
    """
    congestion_term = np.clip((predicted_eta_multiplier - 1.0) / 2.5, 0.0, 1.0)
    obs_ratio = tabular_df["cv_obstacle_area_ratio"].to_numpy(dtype=np.float32)
    water_ratio = tabular_df["cv_water_area_ratio"].to_numpy(dtype=np.float32)
    vis_penalty = 1.0 - np.clip(
        tabular_df["cv_visibility_score"].to_numpy(dtype=np.float32), 0.0, 1.0
    )
    hazard = (
        0.40 * congestion_term
        + 0.30 * np.clip(obs_ratio * 2.0, 0.0, 1.0)
        + 0.20 * np.clip(water_ratio * 2.0, 0.0, 1.0)
        + 0.10 * vis_penalty
    )
    return np.clip(hazard, 0.0, 1.0).astype(np.float32)


class SegmentEtaXGBoostForecaster:
    """Seeded, thread-capped XGBoost regressor for segment travel-time multipliers."""

    def __init__(self, params: XGBoostHyperparameters | None = None) -> None:
        self.params = params or XGBoostHyperparameters()
        self.model: xgb.XGBRegressor | None = None
        self.feature_names: tuple[str, ...] = XGBOOST_TABULAR_FEATURES
        self.best_iteration: int = 0

    def _extract_matrix(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"XGBoost input DataFrame missing required columns: {missing}")
        mat = df[list(self.feature_names)].to_numpy(dtype=np.float32)
        if not np.isfinite(mat).all():
            raise ValueError("XGBoost input matrix contains NaN or infinite feature values.")
        return mat

    def fit(
        self,
        *,
        train_df: pd.DataFrame,
        y_train: np.ndarray,
        val_df: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "SegmentEtaXGBoostForecaster":
        X_train = self._extract_matrix(train_df)
        X_val = self._extract_matrix(val_df)

        reg = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=self.params.n_estimators,
            max_depth=self.params.max_depth,
            learning_rate=self.params.learning_rate,
            subsample=self.params.subsample,
            colsample_bytree=self.params.colsample_bytree,
            reg_alpha=self.params.reg_alpha,
            reg_lambda=self.params.reg_lambda,
            early_stopping_rounds=self.params.early_stopping_rounds,
            n_jobs=self.params.cpu_threads,
            random_state=self.params.seed,
            tree_method="hist",
        )
        reg.fit(
            X_train,
            y_train.astype(np.float32),
            eval_set=[(X_val, y_val.astype(np.float32))],
            verbose=False,
        )
        self.model = reg
        self.best_iteration = int(getattr(reg, "best_iteration", self.params.n_estimators - 1))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SegmentEtaXGBoostForecaster has not been fitted or loaded.")
        X = self._extract_matrix(df)
        preds = self.model.predict(X).astype(np.float32)
        return np.clip(preds, 0.5, 10.0)

    def feature_importances(self) -> dict[str, float]:
        if self.model is None:
            return {}
        scores = self.model.feature_importances_
        return {
            name: round(float(score), 6)
            for name, score in sorted(
                zip(self.feature_names, scores, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        }

    def save(self, target_dir: Path) -> dict[str, Path]:
        if self.model is None:
            raise RuntimeError("Cannot save unfitted SegmentEtaXGBoostForecaster.")
        target_dir.mkdir(parents=True, exist_ok=True)
        model_path = target_dir / "xgboost_eta.ubj"
        cfg_path = target_dir / "xgboost_config.json"
        self.model.get_booster().save_model(str(model_path))
        meta = {
            "hyperparameters": asdict(self.params),
            "feature_names": list(self.feature_names),
            "best_iteration": self.best_iteration,
            "feature_importances": self.feature_importances(),
        }
        cfg_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"weights": model_path, "config": cfg_path}

    @classmethod
    def load(cls, target_dir: Path) -> "SegmentEtaXGBoostForecaster":
        cfg_path = target_dir / "xgboost_config.json"
        model_path = target_dir / "xgboost_eta.ubj"
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        params = XGBoostHyperparameters(**raw_cfg["hyperparameters"])
        inst = cls(params=params)
        reg = xgb.XGBRegressor(n_jobs=params.cpu_threads, random_state=params.seed)
        reg.load_model(str(model_path))
        inst.model = reg
        inst.best_iteration = int(raw_cfg.get("best_iteration", 0))
        return inst
