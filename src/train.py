"""Training pipeline for ensemble comparison."""

import yaml
from src.data_loader import load_dataset
from src.bagging import create_bagging_classifier, create_random_forest
from src.boosting import create_xgboost, create_lightgbm
from src.stacking import create_stacking_classifier
from src.evaluate import evaluate_model


def train(config_path="config/config.yaml"):
    """Train and compare all ensemble methods."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    X_train, X_test, y_train, y_test = load_dataset(
        config["data"]["path"], config["data"]["target"], config["data"]["test_size"]
    )
    models = {
        "Bagging": create_bagging_classifier(),
        "Random Forest": create_random_forest(),
        "XGBoost": create_xgboost(),
        "Stacking": create_stacking_classifier(),
    }
    results = []
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_test, y_test, name)
        results.append(result)
    return results


if __name__ == "__main__":
    train()
