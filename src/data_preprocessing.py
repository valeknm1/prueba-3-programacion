import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def get_preprocessor(numerical_features, categorical_features):
    """
    Arquitectura de Preprocesamiento Desacoplada encapsulada en ColumnTransformer.
    Previene el Data Leakage al no ajustar parámetros de forma global.
    """
    # Pipeline para variables numéricas continuas
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline para variables categóricas o nominales
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Unificación de las ramas de ingeniería de características
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_pipeline, numerical_features),
        ('cat', cat_pipeline, categorical_features)
    ])
    
    return preprocessor

def clean_raw_data(df):
    """
    Eliminación de ruido semántico e identificadores irrelevantes para el negocio.
    """
    columns_to_drop = [col for col in ['PetID', 'Name'] if col in df.columns]
    df_cleaned = df.drop(columns=columns_to_drop, errors='ignore')
    return df_cleaned