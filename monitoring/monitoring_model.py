"""
Monitoring Script for LightFM Model Evaluation.

This script evaluates the LightFM model by calculating the AUC and saves the best value to S3 as a CSV file.

Author: Kevin L.
Date: 2024-10-21
"""

import os
import pandas as pd
import numpy as np
import boto3
import io
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import auc_score
import logging


#python monitoring_model.py 'test'  

def setup_logging(enable_logging: bool) -> logging.Logger:
    """
    Configures logging for the application.

    Args:
        enable_logging (bool): If True, logging is enabled; otherwise, only errors will be logged.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO if enable_logging else logging.ERROR,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    return logger

def load_dataframe_from_s3(s3_client, bucket, key, logger=None):
    
    """
    Loads a DataFrame from S3.

    Args:
        s3_client: Boto3 S3 client instance.
        bucket (str): Name of the S3 bucket.
        key (str): Key of the file in the bucket.
        logger (logging.Logger): Optional logger instance for logging.

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if logger:
        logger.info(f"Loading DataFrame from {bucket}/{key}...")
    response = s3_client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(response['Body'].read()))

def save_auc_to_s3(s3_client, auc_score, s3_path, file_name, logger=None):
    
    """
    Saves evaluation metrics to S3 as a CSV file.

    Args:
        s3_client: Boto3 S3 client instance.
        metrics (list): List of dictionaries containing the metrics.
        s3_path (str): S3 path to save the file.
        file_name (str): Name of the file.
        logger (logging.Logger): Optional logger instance for logging.
    """
    csv_buffer = io.StringIO()
    pd.DataFrame({'AUC': [auc_score]}).to_csv(csv_buffer, index=False)
    bucket, prefix = s3_path.split('/', 1)
    s3_client.put_object(Bucket=bucket, Key=f'{prefix}/{file_name}.csv', Body=csv_buffer.getvalue())
    if logger:
        logger.info(f"AUC score saved to S3 at {s3_path}/{file_name}.csv")

def get_latest_params_file(s3_client, bucket_name, prefix, logger=None):
    """
    Retrieve the latest parameter file from the S3 bucket. If no `best_params` file
    is found, default to `model_params.json`.

    Args:
        s3_client: Boto3 S3 client.
        bucket_name (str): Name of the S3 bucket.
        prefix (str): S3 prefix for the parameters folder.
        logger (logging.Logger): Logger instance.

    Returns:
        str: Key of the selected parameter file.
    """
    if logger:
        logger.info(f"Listing files in {bucket_name}/{prefix}...")

    # List objects in the parameters folder
    response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix)

    if 'Contents' not in response or not response['Contents']:
        if logger:
            logger.warning(f"No files found in {bucket_name}/{prefix}. Using default parameters.")
        return f"{prefix}/model_params.json"

    # Filter and extract only `best_params_` files with their timestamps
    best_params_files = [
        obj['Key'] for obj in response['Contents']
        if obj['Key'].startswith(f"{prefix}/best_params_")
    ]

    # If there are `best_params_` files, select the most recent one
    if best_params_files:
        latest_file = max(
            best_params_files,
            key=lambda x: datetime.strptime(x.split('_')[-1].replace('.json', ''), "%Y-%m-%d")
        )
        if logger:
            logger.info(f"Using the latest parameters file: {latest_file}")
        return latest_file

    # Ensure it returns the default `model_params.json` if no best_params found
    default_params = f"{prefix}/model_params.json"
    if logger:
        logger.info(f"No `best_params` file found. Using default: {default_params}.")
    return default_params



def main(mode: str = 'test', enable_logging: bool = True):
    # Configurar logger
    logger = setup_logging(enable_logging)
    logger.info(f"Starting the monitoring process in '{mode}' mode.")

    # Definir bucket y ruta del dataset según el modo
    bucket_name = 'your-s3-bucket-test' if mode == 'test' else 'your-s3-bucket'
    s3_path_monitoring = f'{bucket_name}/models/recomendation_system/monitoring'
    s3_client = boto3.client('s3')

    # Cargar el dataset desde S3
    now = datetime.now()
    dataset_key = f'predictions/recomendation_system/dataset_input/dataset_input_{now.strftime("%Y-%m")}.csv'
    df_model = load_dataframe_from_s3(s3_client, bucket_name, dataset_key, logger=logger)

    # Dividir los datos en train y test
    #train_data, test_data = train_test_split(df_model, test_size=0.30, random_state=73)
        
    # Crear y configurar el dataset
    dataset = Dataset()
    dataset.fit(
        users=df_model['user_id'].unique(),  # Todos los usuarios
        items=df_model['item_id'].unique(),  # Todos los ítems
        item_features=pd.concat([
            df_model['Lineaproducto_und'],
            df_model['UnidadNegocio'],
            df_model['GeneroProducto'],
            df_model['GamaColor']
        ]).unique()  # Características de ítems
    )
    
    # Dividir los datos por usuarios, evitando interacciones compartidas entre train y test
    train_users, test_users = train_test_split(df_model['user_id'].unique(), test_size=0.3, random_state=73)
    
    # Separar los datos de entrenamiento y prueba por usuario
    train_data = df_model[df_model['user_id'].isin(train_users)]
    test_data = df_model[df_model['user_id'].isin(test_users)]
    
    # Construir interacciones para entrenamiento y prueba
    (interactions_train, _) = dataset.build_interactions([
        (row['user_id'], row['item_id'], row['Prod_rank']) for index, row in train_data.iterrows()
    ])
    (interactions_test, _) = dataset.build_interactions([
        (row['user_id'], row['item_id'], row['Prod_rank']) for index, row in test_data.iterrows()
    ])
    
    # Construir características de ítems
    item_features = dataset.build_item_features([
        (row['item_id'], [row['Lineaproducto_und'], row['UnidadNegocio'], row['GeneroProducto'], row['GamaColor']])
        for index, row in df_model.iterrows()
    ])
    
    print(f"Train interactions: {interactions_train.shape}, Test interactions: {interactions_test.shape}")

    # Cargar los hiperparámetros del modelo desde S3
    #params_key = 'models/recomendation_system/parameters_training/model_params.json'
    #response = s3_client.get_object(Bucket=bucket_name, Key=params_key)
    #model_params = json.load(io.BytesIO(response['Body'].read()))
    #logger.info("Model parameters loaded from S3.")'''
    
    params_prefix = 'models/recomendation_system/parameters_training'
    
    # Obtener el archivo de parámetros más reciente o el por defecto
    params_key = get_latest_params_file(
        s3_client, bucket_name, params_prefix, logger=logger
    )
    
    # Cargar los parámetros desde S3
    response = s3_client.get_object(Bucket=bucket_name, Key=params_key)
    model_params = json.load(io.BytesIO(response['Body'].read()))
    logger.info(f"Model parameters loaded from: {params_key}")
    

    # Inicializar y entrenar el modelo
    supported_params = {k: v for k, v in model_params.items() if k not in ['epochs', 'num_threads']}
    model = LightFM(**supported_params)
    model.fit(interactions_train, item_features=item_features, 
              epochs=model_params['epochs'], 
              num_threads=model_params['num_threads'])
    logger.info("Model trained successfully.")

    # Calcular el AUC en el conjunto de prueba
    auc = auc_score(model, interactions_test, train_interactions=interactions_train, 
                    item_features=item_features, num_threads=model_params['num_threads']).mean()
    logger.info(f"AUC Score: {auc}")

    # Guardar el AUC en S3
    auc_file_name = f'auc_score_{now.strftime("%Y-%m-%d_%H-%M-%S")}'
    save_auc_to_s3(s3_client, auc, s3_path_monitoring, auc_file_name, logger=logger)

    logger.info("Monitoring process completed successfully.")

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    enable_logging = sys.argv[2].lower() == 'true' if len(sys.argv) > 2 else True
    main(mode, enable_logging)
