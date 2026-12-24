"""M1 breach classifiers, M2 resolution-time quantile models and their baselines.

All models take the raw feature frame from ``features.build_features`` and do
their own encoding, so the service can call any of them the same way.

Training protocol (the same for every learned model):
1. fit on the first 85% of the training period, stop early on the last 15%;
2. refit on the whole training period with the number of trees found in 1,
   scaled up by the amount of extra data.
The test period is never used for any choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from . import config
from .encoders import TabularEncoder, make_cv


def log1p_clip(X):
    """log(1 + x) for non-negative numeric columns, so long tails do not dominate."""
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0, None))


def _scaled_iterations(best_iter: int, n_fit: int, n_full: int) -> int:
    return max(50, int(round(best_iter * n_full / max(n_fit, 1))))


# =============================================================================
# M1 - breach classifiers
# =============================================================================
class BreachModel:
    """Common interface: fit / predict_proba / contributions (SHAP)."""

    name = "base"
    explainable = False

    def __init__(self, cat_cols: list[str], num_cols: list[str]):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.best_iteration_ = None

    @property
    def features(self) -> list[str]:
        return self.cat_cols + self.num_cols

    def fit(self, X, y, X_valid=None, y_valid=None):  # pragma: no cover - interface
        raise NotImplementedError

    def refit_full(self, X, y):
        """Refit on the whole training period. Baselines just refit."""
        return self.fit(X, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class GlobalRate(BreachModel):
    name = "global rate"

    def fit(self, X, y, X_valid=None, y_valid=None):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)


class CategoryRate(BreachModel):
    """Breach rate of the ticket category, shrunk towards the global rate."""

    name = "per-category rate"

    def __init__(self, cat_cols, num_cols, column: str = "category", m: int = config.MIN_GROUP_SIZE_BASELINE):
        super().__init__(cat_cols, num_cols)
        self.column = column
        self.m = m

    def fit(self, X, y, X_valid=None, y_valid=None):
        y = pd.Series(np.asarray(y), index=X.index)
        self.global_ = float(y.mean())
        g = y.groupby(X[self.column]).agg(["sum", "count"])
        self.rates_ = ((g["sum"] + self.m * self.global_) / (g["count"] + self.m)).to_dict()
        return self

    def predict_proba(self, X):
        return X[self.column].map(self.rates_).astype(float).fillna(self.global_).to_numpy()


class LogRegModel(BreachModel):
    name = "logistic regression"

    def _pipeline(self) -> Pipeline:
        low = [c for c in self.cat_cols if c in config.LOW_CARDINALITY]
        high = [c for c in self.cat_cols if c not in config.LOW_CARDINALITY]
        pre = ColumnTransformer(
            [
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20), low),
                ("target", Pipeline([
                    ("te", TargetEncoder(cv=make_cv("binary"))),
                    ("scale", StandardScaler()),
                ]), high),
                ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                  ("log", FunctionTransformer(log1p_clip)), ("scale", StandardScaler())]), self.num_cols),
            ]
        )
        return Pipeline([("pre", pre), ("clf", LogisticRegression(C=0.5, max_iter=3000))])

    def fit(self, X, y, X_valid=None, y_valid=None):
        self.pipe_ = self._pipeline().fit(X[self.features], np.asarray(y))
        return self

    def predict_proba(self, X):
        return self.pipe_.predict_proba(X[self.features])[:, 1]


class LGBMBreach(BreachModel):
    name = "LightGBM"
    explainable = True

    def _encoder(self):
        return TabularEncoder(self.cat_cols, self.num_cols, target_type="binary")

    def fit(self, X, y, X_valid=None, y_valid=None):
        self.enc_ = self._encoder()
        Xt = self.enc_.fit_transform(X[self.features], y)
        params = dict(config.LGBM_CLF_PARAMS)
        self.model_ = lgb.LGBMClassifier(**params)
        if X_valid is not None:
            Xv = self.enc_.transform(X_valid[self.features])
            self.model_.fit(Xt, y, eval_X=(Xv,), eval_y=(y_valid,), eval_metric="auc",
                            callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
            self.best_iteration_ = int(self.model_.best_iteration_ or params["n_estimators"])
            self.n_fit_ = len(X)
        else:
            self.model_.fit(Xt, y)
        return self

    def refit_full(self, X, y):
        n_iter = _scaled_iterations(self.best_iteration_, self.n_fit_, len(X)) if self.best_iteration_ else None
        self.enc_ = self._encoder()
        Xt = self.enc_.fit_transform(X[self.features], y)
        params = dict(config.LGBM_CLF_PARAMS)
        if n_iter:
            params["n_estimators"] = n_iter
        self.model_ = lgb.LGBMClassifier(**params).fit(Xt, y)
        self.final_iterations_ = params["n_estimators"]
        return self

    def encode(self, X):
        return self.enc_.transform(X[self.features])

    def predict_proba(self, X):
        return self.model_.predict_proba(self.encode(X))[:, 1]

    def contributions(self, X) -> tuple[pd.DataFrame, float]:
        """SHAP values (log-odds) summed back to the original features."""
        import warnings

        import shap

        Xt = self.encode(X)
        explainer = shap.TreeExplainer(self.model_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # notice about the output format only
            sv = explainer.shap_values(Xt)
        if isinstance(sv, list):  # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        enc = pd.DataFrame(sv, index=X.index, columns=Xt.columns)
        out = enc.T.groupby(pd.Series(self.enc_.origin)).sum().T
        base = explainer.expected_value
        base = float(np.ravel(base)[-1])
        return out[self.features], base


class CatBoostBreach(BreachModel):
    name = "CatBoost"
    explainable = True

    def _pool(self, X, y=None):
        return Pool(X[self.features], label=None if y is None else np.asarray(y), cat_features=self.cat_cols)

    def fit(self, X, y, X_valid=None, y_valid=None):
        params = dict(config.CATBOOST_PARAMS)
        self.model_ = CatBoostClassifier(**params)
        if X_valid is not None:
            self.model_.fit(self._pool(X, y), eval_set=self._pool(X_valid, y_valid),
                            early_stopping_rounds=config.EARLY_STOPPING_ROUNDS, use_best_model=True)
            self.best_iteration_ = int(self.model_.get_best_iteration() + 1)
            self.n_fit_ = len(X)
        else:
            self.model_.fit(self._pool(X, y))
        return self

    def refit_full(self, X, y):
        params = dict(config.CATBOOST_PARAMS)
        if self.best_iteration_:
            params["iterations"] = _scaled_iterations(self.best_iteration_, self.n_fit_, len(X))
        params.pop("eval_metric", None)
        self.model_ = CatBoostClassifier(**params).fit(self._pool(X, y))
        self.final_iterations_ = params["iterations"]
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._pool(X))[:, 1]

    def contributions(self, X) -> tuple[pd.DataFrame, float]:
        sv = self.model_.get_feature_importance(self._pool(X), type="ShapValues")
        out = pd.DataFrame(sv[:, :-1], index=X.index, columns=self.features)
        return out, float(sv[0, -1])


CLASSIFIERS = {
    "global rate": GlobalRate,
    "per-category rate": CategoryRate,
    "logistic regression": LogRegModel,
    "LightGBM": LGBMBreach,
    "CatBoost": CatBoostBreach,
}
BASELINES = ("global rate", "per-category rate")
CANDIDATES = ("logistic regression", "LightGBM", "CatBoost")


# =============================================================================
# M2 - resolution time, quantile regression on log(1 + hours)
# =============================================================================
class QuantileModel:
    name = "base"

    def __init__(self, cat_cols, num_cols, quantiles=config.QUANTILES):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.quantiles = tuple(quantiles)

    @property
    def features(self):
        return self.cat_cols + self.num_cols

    def refit_full(self, X, y_log):
        return self.fit(X, y_log)

    def predict_log(self, X) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def predict_hours(self, X) -> pd.DataFrame:
        return np.expm1(self.predict_log(X)).clip(lower=0)

    @staticmethod
    def _qname(q):
        return f"q{int(round(q * 100)):02d}"


class GlobalQuantiles(QuantileModel):
    name = "global median"

    def fit(self, X, y_log, X_valid=None, y_valid=None):
        self.values_ = {self._qname(q): float(np.quantile(y_log, q)) for q in self.quantiles}
        return self

    def predict_log(self, X):
        return pd.DataFrame({k: np.full(len(X), v) for k, v in self.values_.items()}, index=X.index)


class CategoryQuantiles(QuantileModel):
    name = "per-category median"

    def fit(self, X, y_log, X_valid=None, y_valid=None):
        y = pd.Series(np.asarray(y_log), index=X.index)
        self.global_ = {self._qname(q): float(np.quantile(y, q)) for q in self.quantiles}
        counts = X["category"].value_counts()
        keep = counts[counts >= config.MIN_GROUP_SIZE_BASELINE].index
        mask = X["category"].isin(keep)
        grp = y[mask].groupby(X.loc[mask, "category"])
        self.table_ = {self._qname(q): grp.quantile(q).to_dict() for q in self.quantiles}
        return self

    def predict_log(self, X):
        return pd.DataFrame(
            {k: X["category"].map(self.table_[k]).astype(float).fillna(self.global_[k]).to_numpy()
             for k in self.table_},
            index=X.index,
        )


class LGBMQuantiles(QuantileModel):
    name = "LightGBM quantile"

    def _fit_one(self, Xt, y, q, Xv=None, yv=None, n_estimators=None):
        params = dict(config.LGBM_QUANTILE_PARAMS, alpha=q)
        if n_estimators:
            params["n_estimators"] = n_estimators
        m = lgb.LGBMRegressor(**params)
        if Xv is not None:
            m.fit(Xt, y, eval_X=(Xv,), eval_y=(yv,), eval_metric="quantile",
                  callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
        else:
            m.fit(Xt, y)
        return m

    def fit(self, X, y_log, X_valid=None, y_valid=None):
        self.enc_ = TabularEncoder(self.cat_cols, self.num_cols, target_type="continuous")
        Xt = self.enc_.fit_transform(X[self.features], y_log)
        Xv = self.enc_.transform(X_valid[self.features]) if X_valid is not None else None
        self.models_, self.best_iterations_ = {}, {}
        for q in self.quantiles:
            m = self._fit_one(Xt, y_log, q, Xv, y_valid)
            self.models_[self._qname(q)] = m
            self.best_iterations_[self._qname(q)] = int(m.best_iteration_ or m.n_estimators)
        self.n_fit_ = len(X)
        return self

    def refit_full(self, X, y_log):
        best = getattr(self, "best_iterations_", {})
        n_fit = getattr(self, "n_fit_", len(X))
        self.enc_ = TabularEncoder(self.cat_cols, self.num_cols, target_type="continuous")
        Xt = self.enc_.fit_transform(X[self.features], y_log)
        self.models_ = {}
        for q in self.quantiles:
            k = self._qname(q)
            n_iter = _scaled_iterations(best[k], n_fit, len(X)) if k in best else None
            self.models_[k] = self._fit_one(Xt, y_log, q, n_estimators=n_iter)
        return self

    def predict_log(self, X):
        Xt = self.enc_.transform(X[self.features])
        pred = np.column_stack([self.models_[self._qname(q)].predict(Xt) for q in self.quantiles])
        pred = np.sort(pred, axis=1)  # quantiles must not cross
        return pd.DataFrame(pred, index=X.index, columns=[self._qname(q) for q in self.quantiles]).clip(lower=0)


REGRESSORS = {
    "global median": GlobalQuantiles,
    "per-category median": CategoryQuantiles,
    "LightGBM quantile": LGBMQuantiles,
}
