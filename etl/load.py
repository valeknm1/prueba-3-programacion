import pandas as pd
import os

def load_data(df: pd.DataFrame, output_filename: str = "processed_data.csv") -> str:
    output_dir = os.getenv('PROCESSED_DATA_PATH', './data/processed')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    df.to_csv(output_path, index=False)
    return output_path