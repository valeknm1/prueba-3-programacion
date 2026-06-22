import os

import requests
import streamlit as st

st.set_page_config(
    page_title="Refugio Inteligente - Predicción",
    page_icon="🐾",
    layout="wide",
)

st.title("🐾 Predicción de adopción")
st.write(
    "Completa los datos del animal y el sistema te mostrará "
    "la **probabilidad de adopción**."
)


st.markdown("---")

API_URL_DEFAULT = "http://localhost:8000/predict"
url_api = os.getenv("API_URL", API_URL_DEFAULT)

with st.sidebar:
    st.header("⚙️ Configuración")
    st.caption("Servidor de predicción")
    st.text_input("API_URL", value=url_api, disabled=True)
    st.caption("Si falla, revisa que FastAPI esté en el puerto 8000.")

st.subheader("📝 Datos del animal")
st.caption(
    "Con esta herramienta podrás predecir la probabilidad de adopción de una "
    "mascota."
)


col1, col2 = st.columns(2)

with col1:
    st.markdown("**Salud general**")
    v_health = st.select_slider(
        "Salud general",
        options=["No saludable", "Regular", "Saludable"],
        value="Saludable",
    )

    st.markdown("**Tratamiento**")
    v_treatment = st.select_slider(
        "Tratamiento",
        options=[
            "No recibe tratamiento",
            "Tratamiento parcial",
            "Tratamiento completo",
        ],
        value="Tratamiento parcial",
    )


    st.caption(
        "El modelo se entrenó con 4 features numéricas: Type, AgeMonths, "
        "HealthCondition y TimeInShelterDays. Ajusta inputs para que tengan "
        "el mismo significado."
    )


with col2:
    st.markdown("**Tipo de mascota**")
    v_pet_type = st.select_slider(
        "Tipo",
        options=["Gato", "Perro", "Otro"],
        value="Perro",
    )

    st.markdown("**Tamaño**")
    v_size = st.select_slider(
        "Tamaño",
        options=["Pequeño", "Mediano", "Grande"],
        value="Mediano",
    )

st.markdown("---")

st.subheader("🧩 Información adicional (opcional)")
st.caption("Si no tienes el dato, déjalo en el valor por defecto.")

col_age1, col_age2 = st.columns(2)
with col_age1:
    v_age_years = st.number_input(
        "Edad del animal (años)",
        min_value=0.0,
        max_value=50.0,
        value=3.0,
        step=0.5,
    )
with col_age2:
    v_time_in_shelter_days = st.number_input(
        "Días en refugio",
        min_value=0.0,
        max_value=365.0,
        value=30.0,
        step=1.0,
    )



def cat_to_0_3(option: str, options: list[str]) -> float:
    idx = options.index(option)
    return float(idx)


health_options = ["No saludable", "Regular", "Saludable"]
treatment_options = [
    "No recibe tratamiento",
    "Tratamiento parcial",
    "Tratamiento completo",
]

pet_type_options = ["Gato", "Perro", "Otro"]
size_options = ["Pequeño", "Mediano", "Grande"]
# Nota: el modelo actual espera 4 inputs en la UI.
# Para mantener compatibilidad sin reentrenar, edad/peso no se usan directamente.



health_0_3 = cat_to_0_3(v_health, health_options)
treatment_0_3 = cat_to_0_3(v_treatment, treatment_options)
p_type_0_3 = cat_to_0_3(v_pet_type, pet_type_options)
size_0_3 = cat_to_0_3(v_size, size_options)

# Vector en el mismo orden del entrenamiento del modelo:
# [Type, AgeMonths, HealthCondition, TimeInShelterDays]
# Type: 0=Gato, 1=Perro. (Otro -> 0)

type_0_1 = 1.0 if v_pet_type == "Perro" else 0.0
age_months = float(v_age_years) * 12.0
health_condition = float(health_0_3)
time_in_shelter_days = float(v_time_in_shelter_days)

vector_4 = [
    float(type_0_1),
    float(age_months),
    float(health_condition),
    float(time_in_shelter_days),
]

if st.button("🚀 Calcular probabilidad de adopción", use_container_width=True):
    payload = {"features": vector_4}

    with st.spinner("Calculando con el modelo..."):
        try:
            response = requests.post(url_api, json=payload, timeout=10)
            if response.status_code != 200:
                st.error(f"Error del servidor ({response.status_code}).")
                st.stop()

            res_json = response.json()
            prediction = int(res_json.get("prediction", 0))
            prob = float(res_json.get("adoption_probability", 0.0))

            st.markdown("### ✅ Resultado")
            st.metric("Probabilidad de adopción", f"{prob*100:.1f}%")

            if prediction == 1:
                st.success("🎉 Resultado: adopción probable")
            else:
                st.warning("⚠️ Resultado: adopción poco probable")

        except requests.exceptions.ConnectionError:
            st.error("No se pudo conectar al servidor. Revisa el puerto (8000).")
        except Exception as e:
            st.error(f"Fallo al calcular la predicción: {e}")


