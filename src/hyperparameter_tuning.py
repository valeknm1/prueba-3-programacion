from sklearn.model_selection import RandomizedSearchCV, GridSearchCV

def tune_hyperparameters(pipeline, param_grid: dict, X_train, y_train, search_type: str = 'random', cv: int = 5, n_iter: int = 10, random_state: int = 42):
    """Optimiza los hiperparámetros del clasificador contenido en el pipeline."""
    if search_type == 'random':
        search = RandomizedSearchCV(
            pipeline, param_distributions=param_grid, n_iter=n_iter, 
            cv=cv, scoring='f1_macro', random_state=random_state, n_jobs=-1
        )
    elif search_type == 'grid':
        search = GridSearchCV(
            pipeline, param_grid=param_grid, cv=cv, scoring='f1_macro', n_jobs=-1
        )
    else:
        raise ValueError("Tipo inválido. Use 'random' o 'grid'.")
        
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, search.best_score_