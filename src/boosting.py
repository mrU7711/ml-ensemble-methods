"""Boosting ensemble implementations."""

from xgboost import XGBClassifier


def create_xgboost(n_estimators=100, learning_rate=0.1, max_depth=6):
    """Create XGBoost classifier."""
    return XGBClassifier(
        n_estimators=n_estimators, learning_rate=learning_rate,
        max_depth=max_depth, random_state=42, use_label_encoder=False,
        eval_metric="logloss",
    )


def create_lightgbm(n_estimators=100, learning_rate=0.1):
    """Create LightGBM classifier."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate,
            random_state=42, verbose=-1,
        )
    except ImportError:
        return create_xgboost(n_estimators, learning_rate)
