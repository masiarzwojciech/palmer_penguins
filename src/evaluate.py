import pandas as pd
import pickle
import json
import sys
import yaml
import mlflow
from sklearn.metrics import accuracy_score, f1_score
from mlflow.models.signature import infer_signature

def evaluate(test_path: str, model_path: str, encoder_path: str, metrics_path: str):
    print("Wczytywanie danych testowych i modelu...")
    
    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=["species"])
    y_test = test_df["species"]

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)

    # Predykcja
    y_pred = model.predict(X_test)

    # Metryki
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 (weighted): {f1:.4f}")

    # Zapis do metrics.json (dla DVC)
    metrics = {"accuracy": accuracy, "f1_score": f1}
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metryki zapisane do {metrics_path}")

    # Zapis do MLflow jako run "best-model"
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    mlflow.set_experiment("penguins-optuna")

    with mlflow.start_run(run_name="best-model"):
        # Parametry modelu
        mlflow.log_params(model.get_params())

        # Metryki
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        # Model z sygnaturą
        signature = infer_signature(X_test, y_pred)
        mlflow.sklearn.log_model(model, "model", signature=signature)

    print("Zapisano run 'best-model' do MLflow")

if __name__ == "__main__":
    test_path    = sys.argv[1]
    model_path   = sys.argv[2]
    encoder_path = sys.argv[3]
    metrics_path = sys.argv[4]

    evaluate(test_path, model_path, encoder_path, metrics_path)