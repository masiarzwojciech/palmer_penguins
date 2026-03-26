# Palmer Penguins — End-to-End ML Pipeline

Projekt klasyfikacji 3 gatunków pingwinów (Adelie, Chinstrap, Gentoo) 
z wykorzystaniem DVC, MLflow, Optuna i BentoML.

## Zbiór danych

**OpenML id: 42585** — 344 próbki, 6 cech, 3 klasy.

| Cecha | Typ |
|-------|-----|
| culmen_length_mm | numeryczna |
| culmen_depth_mm | numeryczna |
| flipper_length_mm | numeryczna |
| body_mass_g | numeryczna |
| island | kategoryczna (Biscoe / Dream / Torgersen) |
| sex | kategoryczna (MALE / FEMALE) |

## Struktura projektu
```
palmer_penguins/
├── params.yaml          # parametry pipeline'u
├── dvc.yaml             # definicja etapów DVC
├── service.py           # serwis BentoML
├── src/
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── evaluate.py
│   └── register_bentoml.py
├── data/                # dane (śledzone przez DVC)
└── models/              # modele (śledzone przez DVC)
```

## Technologie

- **DVC** — zarządzanie pipeline'em i metrykami
- **MLflow** — śledzenie eksperymentów
- **Optuna** — optymalizacja hiperparametrów
- **BentoML** — serwowanie modelu przez REST API
- **scikit-learn** — RandomForestClassifier

## Uruchomienie

### 1. Instalacja zależności
```bash
pip install dvc mlflow optuna optuna-integration scikit-learn pandas numpy bentoml openml
```

### 2. Uruchomienie pipeline'u
```bash
dvc repro
```

### 3. Podgląd metryk
```bash
dvc metrics show
```

### 4. Porównanie eksperymentów
```bash
dvc metrics diff HEAD~1 HEAD
```

### 5. Uruchomienie serwisu
```bash
bentoml serve service:PenguinsService
```

### 6. Testowe zapytanie
```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "culmen_length_mm": 45.0,
    "culmen_depth_mm": 14.0,
    "flipper_length_mm": 210.0,
    "body_mass_g": 4500.0,
    "sex": "MALE",
    "island": "Biscoe"
  }'
```

Odpowiedź:
```json
{"species": "Gentoo"}
```

## Pipeline
```
[download_data] → [prepare_data] → [train_model] → [evaluate]
                                                 → [register_bentoml]
```

## Wyniki

| Metryka | Wartość |
|---------|---------|
| Accuracy | 1.0 |
| F1 (weighted) | 1.0 |