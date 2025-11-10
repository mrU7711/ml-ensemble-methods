"""Evaluation metrics for ensemble models."""

from sklearn.metrics import accuracy_score, f1_score, classification_report


def evaluate_model(model, X_test, y_test, name="Model"):
    """Evaluate and print model performance."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    print(f"{name}: Accuracy={acc:.4f}, F1={f1:.4f}")
    return {"accuracy": acc, "f1": f1, "name": name}
