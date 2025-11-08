"""Stacking ensemble implementation."""

from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from src.boosting import create_xgboost


def create_stacking_classifier(cv_folds=5):
    """Create a Stacking classifier."""
    base_estimators = [
        ("rf", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("xgb", create_xgboost(n_estimators=50)),
        ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
    ]
    return StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(random_state=42),
        cv=cv_folds,
    )
