# TODO
- [x] Revisar y entender cómo el Streamlit arma el vector de 26 features (src/app.py)
- [x] Ajustar la UI: inputs con sentido (sin “Z-score” como si fueran valores directos del usuario)
- [x] Reemplazar opciones ficticias por opciones consistentes con el mapeo de índices actual (y/o con el dataset si se puede)
- [x] Centralizar el mapeo de indices (para evitar valores hardcodeados dispersos)
- [x] Mantener payload de 26 floats siempre
- [x] Validar el endpoint (API_URL) y mostrar errores claros
- [x] Ejecutar pruebas locales (uvicorn + streamlit) y confirmar que la predicción responde

- [x] Mejorar títulos/labels en Streamlit y evitar que se puedan ingresar valores negativos (validación explícita)
- [x] Nombrar los inputs con nombres significativos (Edad/Raza/Tamaño/Salud) en lugar de A/B/C/D




