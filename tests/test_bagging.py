"""Tests for bagging module."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from src.bagging import create_bagging_classifier, create_random_forest


class TestBagging:
    def setup_method(self):
        self.X, self.y = make_classification(n_samples=100, n_features=5, random_state=42)

    def test_bagging_fit_predict(self):
        model = create_bagging_classifier(n_estimators=10)
        model.fit(self.X, self.y)
        preds = model.predict(self.X)
        assert len(preds) == 100

    def test_random_forest(self):
        model = create_random_forest(n_estimators=10)
        model.fit(self.X, self.y)
        acc = model.score(self.X, self.y)
        assert acc > 0.7
