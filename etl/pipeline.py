from extract import run_extraction
from transform import clean_and_merge_data
from load import load_data

def run_etl_pipeline():
    df_raw, json_data, api_data = run_extraction()
    df_processed = clean_and_merge_data(df_raw, json_data, api_data)
    load_data(df_processed)
    print("ETL Completado con éxito.")

if __name__ == "__main__":
    run_etl_pipeline()