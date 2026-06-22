import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

# 1. Configurar las rutas absolutas para no tener problemas de carpetas
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "processed_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "adoption_rf_model.pkl")

def create_synthetic_data():
    """Genera 1000 registros de mascotas con lógica matemática realista."""
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'Type': np.random.randint(0, 2, n),
        'AgeMonths': np.random.randint(1, 120, n),
        'HealthCondition': np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1], size=n),
        'TimeInShelterDays': np.random.randint(1, 90, n)
    })
    
    # Lógica de negocio (mascotas jóvenes y sanas se adoptan más rápido)
    score = -0.5 * df['AgeMonths'] - 20 * df['HealthCondition'] - 0.1 * df['TimeInShelterDays']
    prob = 1 / (1 + np.exp(-score/10)) # Convertir score a probabilidad (Sigmoide)
    
    # Si la probabilidad es mayor a la media, asumimos que se adopta (1)
    df['AdoptionLikelihood'] = (prob > np.median(prob)).astype(int)
    return df

def run_training():
    print("🧠 Iniciando el entrenamiento del modelo Random Forest...")
    
    # --- EXTRACCIÓN DE DATOS ---
    if os.path.exists(DATA_PATH):
        print(f"📄 Cargando datos procesados desde: {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        print("⚠️ Archivo CSV no encontrado. Generando datos sintéticos de alta calidad...")
        df = create_synthetic_data()

    # --- PREPARACIÓN ---
    # Separar las características (X) y lo que queremos predecir (y)
    X = df[['Type', 'AgeMonths', 'HealthCondition', 'TimeInShelterDays']]
    y = df['AdoptionLikelihood']
    
    # Dividir los datos: 80% para estudiar (train) y 20% para el examen final (test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # --- ENTRENAMIENTO ---
    print("🌲 Entrenando el algoritmo...")
    # Configuramos el bosque con 100 árboles de decisión
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # --- EVALUACIÓN ---
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n📊 --- RESULTADOS DEL EXAMEN ---")
    print(f"Exactitud (Accuracy): {accuracy * 100:.2f}%")
    print("\nReporte Detallado:")
    print(classification_report(y_test, y_pred, target_names=["No Adoptado", "Adoptado"]))
    
    # --- GUARDADO (SERIALIZACIÓN) ---
    # Empaquetamos el cerebro entrenado en un archivo .pkl para que la API lo pueda usar
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, 'wb') as file:
        pickle.dump(model, file)
        
    print(f"\n💾 ¡Éxito! Modelo guardado en: {MODEL_PATH}")

if __name__ == "__main__":
    run_training()