from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def build_model_pipeline(preprocessor, classifier_name: str = 'random_forest', random_state: int = 42) -> Pipeline:
    classifiers = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'random_forest': RandomForestClassifier(random_state=random_state),
        'gradient_boosting': HistGradientBoostingClassifier(random_state=random_state)
    }
    
    if classifier_name not in classifiers:
        raise ValueError(f"⚠️ Modelo '{classifier_name}' no soportado.")
        
    return Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifiers[classifier_name])
    ])