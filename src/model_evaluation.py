import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_validate
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def evaluate_with_cv(pipeline, X, y, cv=5):
    scoring = {
        'accuracy': 'accuracy',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro',
        'f1_macro': 'f1_macro'
    }
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
    
    return {
        'F1_Macro_Mean': scores['test_f1_macro'].mean(),
        'F1_Macro_Std': scores['test_f1_macro'].std(),
        'Accuracy_Mean': scores['test_accuracy'].mean(),
        'Precision_Mean': scores['test_precision_macro'].mean(),
        'Recall_Mean': scores['test_recall_macro'].mean()
    }

def save_confusion_matrix(model, X_test, y_test, model_name="Modelo"):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Clase 0', 'Clase 1'])
    disp.plot(cmap='Blues', values_format='d')
    plt.title(f'Matriz de Confusión - {model_name}')
    
    os.makedirs('../results/plots', exist_ok=True)
    plt.savefig(f'../results/plots/cm_{model_name}.png', bbox_inches='tight')
    plt.close()