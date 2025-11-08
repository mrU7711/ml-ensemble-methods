"""Bagging ensemble implementation."""

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def create_bagging_classifier(n_estimators=50, max_samples=0.8):
    """Create a Bagging classifier."""
    return BaggingClassifier(
        estimator=DecisionTreeClassifier(),
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=42,
    )


def create_random_forest(n_estimators=100, max_depth=10):
    """Create a Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42
    )
