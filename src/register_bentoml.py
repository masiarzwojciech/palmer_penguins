import pickle
import sys
import mlflow
import bentoml

def register_bentoml(model_path: str, encoder_path: str):
    print("Wczytywanie modelu i encodera...")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(encoder_path, "rb") as f:
        encoder = pickle.load(f)

    # Rejestracja w BentoML store
    saved_model = bentoml.sklearn.save_model("penguins_classifier", model)
    saved_encoder = bentoml.sklearn.save_model("penguins_encoder", encoder)

    print(f"Model zarejestrowany: {saved_model}")
    print(f"Encoder zarejestrowany: {saved_encoder}")

    # Log do MLflow
    mlflow.set_experiment("penguins-optuna")

    with mlflow.start_run(run_name="bentoml-registration"):
        mlflow.log_param("bentoml_model", str(saved_model))
        mlflow.log_param("bentoml_encoder", str(saved_encoder))

    print("Rejestracja zalogowana do MLflow")

if __name__ == "__main__":
    model_path   = sys.argv[1]
    encoder_path = sys.argv[2]

    register_bentoml(model_path, encoder_path)