import bentoml
import numpy as np
from pydantic import BaseModel

class PenguinFeatures(BaseModel):
    culmen_length_mm: float
    culmen_depth_mm: float
    flipper_length_mm: float
    body_mass_g: float
    sex: str      # "MALE" / "FEMALE"
    island: str   # "Biscoe" / "Dream" / "Torgersen"

@bentoml.service(name="PenguinsService")
class PenguinsService:

    def __init__(self):
        # Załaduj model i encoder z BentoML store
        self.model = bentoml.sklearn.load_model("penguins_classifier:latest")
        self.encoder = bentoml.sklearn.load_model("penguins_encoder:latest")

    @bentoml.api()
    def predict(self, features: PenguinFeatures) -> dict:
        # Kodowanie kategoryczne
        cat_data = np.array([[features.island, features.sex]])
        cat_encoded = self.encoder.transform(cat_data)

        # Cechy numeryczne
        num_data = np.array([[
            features.culmen_length_mm,
            features.culmen_depth_mm,
            features.flipper_length_mm,
            features.body_mass_g
        ]])

        # Złącz numeryczne z zakodowanymi kategorycznymi
        X = np.concatenate([num_data, cat_encoded], axis=1)

        # Predykcja
        prediction = self.model.predict(X)

        return {"species": prediction[0]}