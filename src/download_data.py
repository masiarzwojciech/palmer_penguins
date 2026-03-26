import openml
import pandas as pd
import sys

def download_data(output_path: str):
    print("Pobieranie danych z OpenML (id: 42585)...")
    
    dataset = openml.datasets.get_dataset(42585)
    X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
    
    # Łączymy cechy z etykietą w jeden DataFrame
    df = X.copy()
    df["species"] = y
    
    df.to_csv(output_path, index=False)
    print(f"Zapisano {len(df)} wierszy do {output_path}")

if __name__ == "__main__":
    output_path = sys.argv[1]
    download_data(output_path)