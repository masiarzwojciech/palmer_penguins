import pandas as pd
import numpy as np
import pickle
import sys
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

def prepare_data(input_path: str, train_path: str, test_path: str, encoder_path: str):
    # Wczytaj parametry
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    
    test_size = params["data"]["test_size"]
    random_state = params["data"]["random_state"]

    print("Wczytywanie danych...")
    df = pd.read_csv(input_path)
    print(f"Przed dropna: {len(df)} wierszy")

    # Usuń wiersze z brakującymi wartościami
    df = df.dropna()
    print(f"Po dropna: {len(df)} wierszy")

    # Zmienne kategoryczne do zakodowania
    cat_columns = ["island", "sex"]

    # Trenujemy encoder TYLKO na danych treningowych
    X = df.drop(columns=["species"])
    y = df["species"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Dopasuj i zapisz encoder
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder.fit(X_train_raw[cat_columns])

    with open(encoder_path, "wb") as f:
        pickle.dump(encoder, f)
    print(f"Encoder zapisany do {encoder_path}")

    # Funkcja pomocnicza — koduje kategoryczne i skleja z numerycznymi
    def encode(X_raw):
        cat_encoded = encoder.transform(X_raw[cat_columns])
        cat_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(cat_columns), index=X_raw.index)
        num_df = X_raw.drop(columns=cat_columns)
        return pd.concat([num_df, cat_df], axis=1)

    X_train = encode(X_train_raw)
    X_test = encode(X_test_raw)

    # Złóż z powrotem train i test
    train_df = X_train.copy()
    train_df["species"] = y_train

    test_df = X_test.copy()
    test_df["species"] = y_test

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Zapisano {len(train_df)} wierszy do {train_path}")
    print(f"Zapisano {len(test_df)} wierszy do {test_path}")

if __name__ == "__main__":
    input_path   = sys.argv[1]
    train_path   = sys.argv[2]
    test_path    = sys.argv[3]
    encoder_path = sys.argv[4]

    prepare_data(input_path, train_path, test_path, encoder_path)