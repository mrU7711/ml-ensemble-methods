"""Tests for stacking module."""

import pytest
import numpy as np
from sklearn.datasets import make_classification
from src.stacking import create_stacking_classifier


class TestStacking:
    def test_stacking_fit_predict(self):
        X, y = make_classification(n_samples=100, n_features=5, random_state=42)
        model = create_stacking_classifier(cv_folds=3)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == 100
