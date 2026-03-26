import pandas as pd
import pickle
import sys
import yaml
import mlflow
import optuna
from optuna.integration.mlflow import MLflowCallback
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def train_model(train_path: str, model_path: str):
    # Wczytaj parametry
    with open("params.yaml") as f:
        params = yaml.safe_load(f)

    n_trials     = params["train"]["n_trials"]
    cv_folds     = params["train"]["cv_folds"]
    random_state = params["train"]["random_state"]

    print("Wczytywanie danych treningowych...")
    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=["species"])
    y_train = train_df["species"]

    # Konfiguracja MLflow
    mlflow.set_experiment("penguins-optuna")

    # Callback — każda próba Optuna = osobny run w MLflow
    mlflow_callback = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="cv_score"
    )

    def objective(trial):
        # Hiperparametry do przeszukania
        n_estimators      = trial.suggest_int("n_estimators", 50, 300)
        max_depth         = trial.suggest_int("max_depth", 2, 20)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
        min_samples_leaf  = trial.suggest_int("min_samples_leaf", 1, 10)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )

        scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="accuracy")
        return scores.mean()

    # Uruchom optymalizację
    print(f"Uruchamianie Optuna ({n_trials} prób)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, callbacks=[mlflow_callback])

    # Trenuj najlepszy model na pełnym zbiorze treningowym
    best_params = study.best_params
    print(f"Najlepsze parametry: {best_params}")
    print(f"Najlepszy wynik CV: {study.best_value:.4f}")

    best_model = RandomForestClassifier(
        **best_params,
        random_state=random_state
    )
    best_model.fit(X_train, y_train)

    # Zapisz model
    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"Model zapisany do {model_path}")

if __name__ == "__main__":
    train_path = sys.argv[1]
    model_path = sys.argv[2]
    train_model(train_path, model_path)