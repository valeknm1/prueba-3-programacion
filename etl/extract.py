import pandas as pd
import json
import logging
import os
from typing import Tuple, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Extractor")

def extract_main_csv(file_path: str) -> pd.DataFrame:
    try:
        # Simulamos la lectura creando un DataFrame falso si el archivo no existe
        if not os.path.exists(file_path):
            logger.warning(f"Archivo {file_path} no encontrado. Usando datos simulados.")
            return pd.DataFrame({
                'PetID': [1, 2], 'Name': ['Fido', 'Luna'], 
                'AgeMonths': [12, 5], 'HealthCondition': [0, 1], 'AdoptionLikelihood': [1, 0]
            })
        return pd.read_csv(file_path)
    except Exception as e:
        logger.error(f"Error: {e}")
        raise

def run_extraction() -> Tuple[pd.DataFrame, list, dict]:
    raw_path = os.getenv('RAW_DATA_PATH', './data/raw')
    df_main = extract_main_csv(f"{raw_path}/pet_adoption_data.csv")
    return df_main, [], {"status": 200, "data": {"capacidad_disponible": 45}}