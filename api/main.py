import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

app = FastAPI(title="API de Predicción - Set de Datos Numérico")

# Cargar el modelo matemático
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "adoption_rf_model.pkl")


try:
    model = joblib.load(MODEL_PATH)
    print("🧠 ¡Modelo numérico cargado con éxito!")
except Exception as e:
    print(f"⚠️ Error al cargar el modelo en {MODEL_PATH}: {e}")
    model = None

# Número real de features que espera el modelo
EXPECTED_N_FEATURES = int(getattr(model, "n_features_in_", 0)) if model is not None else 0

# Seguridad: el modelo entrenado en este proyecto usa 4 features
# (Type, AgeMonths, HealthCondition, TimeInShelterDays)
if EXPECTED_N_FEATURES <= 0:
    EXPECTED_N_FEATURES = 4


# Definimos que la API reciba un vector numérico plano
class PredictionInput(BaseModel):
    features: List[float]


@app.post("/predict")
def predict_adoption(input_data: PredictionInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo no disponible en el servidor.")
    
    try:
        raw_features = input_data.features

        if len(raw_features) != EXPECTED_N_FEATURES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"El modelo requiere exactamente {EXPECTED_N_FEATURES} variables. "
                    f"Recibidas: {len(raw_features)}"
                ),
            )


        # Convertir a matriz bidimensional (1 fila, n_features)
        matrix = np.array(raw_features, dtype=float).reshape(1, -1)

        # Crear DataFrame con nombres de columnas ("0", "1", ..., "n_features-1")
        columns_text = [str(i) for i in range(EXPECTED_N_FEATURES)]
        input_df = pd.DataFrame(matrix, columns=columns_text)

        
        # Ejecutar inferencia
        prediction = model.predict(input_df)[0]
        prob_matrix = model.predict_proba(input_df)

        # Asegurar que la probabilidad corresponde a la clase 1 (Adoptado)
        # En RandomForestClassifier, el orden de columnas en predict_proba depende de model.classes_.
        if prob_matrix is None:
            prob = 1.0
        else:
            classes = getattr(model, "classes_", None)
            if classes is None:
                # fallback (comportamiento anterior)
                prob = float(prob_matrix[0][1])
            else:
                # buscar índice de la clase 1
                idx = int(np.where(classes == 1)[0][0]) if np.any(classes == 1) else 0
                prob = float(prob_matrix[0][idx])

        return {
            "adoption_probability": prob,
            "prediction": int(prediction)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error en la inferencia interna del modelo: {str(e)}")