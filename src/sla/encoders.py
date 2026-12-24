"""Encoding of categorical columns with many values.

Every categorical column becomes two numbers:
* ``freq_<col>`` - share of training rows with this value (unseen -> 0);
* ``te_<col>``   - target encoding. On the training rows it is computed with
  cross-fitting (scikit-learn ``TargetEncoder.fit_transform`` uses K folds),
  so a row never sees its own label. New rows get the encoding learned on the
  whole training set.
Numeric columns pass through unchanged (gradient boosting handles NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from . import config


def make_cv(target_type: str, n_splits: int = config.TARGET_ENCODER_CV, random_state: int = config.RANDOM_STATE):
    """Shuffled folds for the cross-fitting of target encodings."""
    if target_type == "binary":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


class TabularEncoder:
    def __init__(self, cat_cols: list[str], num_cols: list[str], target_type: str = "binary",
                 cv: int = config.TARGET_ENCODER_CV, random_state: int = config.RANDOM_STATE):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.target_type = target_type
        self.cv = cv
        self.random_state = random_state

    # names -------------------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        return self.num_cols + [f"freq_{c}" for c in self.cat_cols] + [f"te_{c}" for c in self.cat_cols]

    @property
    def origin(self) -> dict[str, str]:
        """Encoded column -> original feature."""
        m = {c: c for c in self.num_cols}
        for c in self.cat_cols:
            m[f"freq_{c}"] = c
            m[f"te_{c}"] = c
        return m

    # fitting -----------------------------------------------------------
    def _freq(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.cat_cols:
            out[f"freq_{c}"] = X[c].map(self.freq_maps_[c]).astype(float).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        self.freq_maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.cat_cols}
        self.te_ = TargetEncoder(target_type=self.target_type, cv=make_cv(self.target_type, self.cv, self.random_state))
        te = self.te_.fit_transform(X[self.cat_cols].astype(str), np.asarray(y))
        return self._assemble(X, te)

    def fit(self, X: pd.DataFrame, y) -> "TabularEncoder":
        self.fit_transform(X, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        te = self.te_.transform(X[self.cat_cols].astype(str))
        return self._assemble(X, te)

    def _assemble(self, X: pd.DataFrame, te: np.ndarray) -> pd.DataFrame:
        num = X[self.num_cols].astype(float)
        freq = self._freq(X)
        te_df = pd.DataFrame(te, index=X.index, columns=[f"te_{c}" for c in self.cat_cols])
        return pd.concat([num, freq, te_df], axis=1)[self.feature_names]
