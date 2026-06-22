import pandas as pd
import logging

logger = logging.getLogger("Transformer")

def validate_schema(df: pd.DataFrame) -> bool:
    for col in ['AgeMonths', 'HealthCondition']:
        if col not in df.columns:
            return False 
    return True

def clean_and_merge_data(df_main: pd.DataFrame, medical_data: list, api_data: dict) -> pd.DataFrame:
    df_clean = df_main.copy()
    cols_to_drop = ['Name', 'PetID']
    df_clean = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])
    
    if 'AdoptionLikelihood' in df_clean.columns:
        df_clean = df_clean.dropna(subset=['AdoptionLikelihood'])
        
    df_clean.fillna(df_clean.median(numeric_only=True), inplace=True)
    return df_clean