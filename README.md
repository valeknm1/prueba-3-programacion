# Proyecto de Predicción de Estado de Adopción de Mascotas 🐾

Este proyecto implementa un ciclo completo de Machine Learning para predecir el estado de adopción de mascotas utilizando el dataset de Kaggle. Integra análisis exploratorio, aprendizaje no supervisado (PCA y K-Means), modelos supervisados con pipelines de Scikit-learn, validación cruzada y optimización de hiperparámetros.

## 🚀 Estructura del Proyecto
* `notebooks/`: Flujos de trabajo experimentales paso a paso.
* `src/`: Módulos de Python con código limpio, modular y reutilizable.
* `results/`: Gráficos, métricas y reportes generados.

## 📦 Instalación y Requisitos
Para garantizar la reproducibilidad, instala las dependencias ejecutando:
```bash
pip install -r requirements.txt
```

## ▶️ Ejecución Local
Abre dos terminales y ejecuta:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run src/app.py --server.port 8501
```

## 🧹 Lint (reemplazo de streamlint)
Este repo no incluye `streamlint` como herramienta instalable.

Usa `ruff`:
```bash
python -m pip install ruff
python -m ruff check src/app.py
```

Si prefieres Docker, asegúrate de que Docker Desktop esté en ejecución y lanza:
```bash
docker compose up --build
```

