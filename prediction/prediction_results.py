"""
Prediction_resuts Script for LightFM Model in where predicting ten products per user

This script uses the LightFM model to predict ten products for each user. The predictions are saved to S3 as a CSV file.

Author: Kevin L.
Date: 2024-10-21
"""

import os
import pandas as pd
import numpy as np
import joblib
import time
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
from lightfm import LightFM
from lightfm.data import Dataset
import boto3
import io
from datetime import datetime
from boto3.s3.transfer import TransferConfig ## to load the big pickle file
import time
import logging
import json


#from concurrent.futures import ThreadPoolExecutor, as_completed ## to use threads
#python prediction_results.py 'test'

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


def get_athena_query_results(query, database, output_location, region_name='us-east-1', logger=None):
    """
    Executes an Athena query and returns the result as a DataFrame.

    Args:
        query (str): SQL query to execute.
        database (str): Database to use in Athena.
        output_location (str): S3 path to store query results.
        region_name (str): AWS region name for Athena.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: Query results as a DataFrame.
    """
    client = boto3.client('athena', region_name=region_name)
    if logger:
        logger.info('Executing Athena query...')

    response = client.start_query_execution(
        QueryString=query,
        QueryExecutionContext={'Database': database},
        ResultConfiguration={'OutputLocation': output_location}
    )

    query_execution_id = response['QueryExecutionId']
    while True:
        status = client.get_query_execution(QueryExecutionId=query_execution_id)['QueryExecution']['Status']['State']
        if status in ['SUCCEEDED', 'FAILED', 'CANCELLED']:
            break
        time.sleep(2)

    if status != 'SUCCEEDED':
        if logger:
            logger.error(f"Query failed with status: {status}")
        raise Exception(f"Query failed or was cancelled with status: {status}")

    bucket = output_location.split('/')[2]
    key = '/'.join(output_location.split('/')[3:]) + f"{query_execution_id}.csv"
    obj = boto3.client('s3').get_object(Bucket=bucket, Key=key)

    if logger:
        logger.info('Athena query completed. Loading results...')

    return pd.read_csv(io.BytesIO(obj['Body'].read()), encoding='utf-8')


def save_dataframe_to_s3(s3_client, df, s3_path, file_name, logger=None):
    """
    Saves a DataFrame as a CSV file to S3.

    Args:
        s3_client (boto3.client): Boto3 S3 client.
        df (pd.DataFrame): DataFrame to save.
        s3_path (str): S3 path for saving the DataFrame.
        file_name (str): Name of the file to save.
        logger (logging.Logger): Logger instance for logging messages.
    """
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    bucket, prefix = s3_path.split('/', 1)
    s3_client.put_object(Bucket=bucket, Key=f'{prefix}/{file_name}.csv', Body=csv_buffer.getvalue())

    if logger:
        logger.info(f"DataFrame saved to S3 at {s3_path}/{file_name}.csv")


def load_model_from_s3(s3_client, bucket_name, prefix, logger=None):
    """
    Loads a model and its encoders from S3.

    Args:
        s3_client (boto3.client): Boto3 S3 client.
        bucket_name (str): S3 bucket name.
        prefix (str): S3 prefix for the encoders.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: A tuple containing the model, user encoder, item encoder, and model name.
    """
    if logger:
        logger.info("Loading model and encoders from S3...")

    #last_model_name = 'lightfm_model_training'
    #config = TransferConfig(multipart_threshold=250 * 1024 ** 2, max_concurrency=10, multipart_chunksize=250 * 1024 ** 2)

    #with open('temp.pkl', 'wb') as model_obj:
    #    s3_client.download_fileobj(bucket_name, f'models/recomendation_system/saved_models/{last_model_name}.pkl', model_obj, Config=config)

    #with open('temp.pkl', 'rb') as model_obj:
    #    model = joblib.load(model_obj)

    user_encoder_obj = s3_client.get_object(Bucket=bucket_name, Key=f'{prefix}/user_encoder.pkl')
    item_encoder_obj = s3_client.get_object(Bucket=bucket_name, Key=f'{prefix}/item_encoder.pkl')

    user_encoder = joblib.load(io.BytesIO(user_encoder_obj['Body'].read()))
    item_encoder = joblib.load(io.BytesIO(item_encoder_obj['Body'].read()))

    if logger:
        logger.info("Model and encoders loaded successfully.")

    return user_encoder, item_encoder


def load_sparse_matrix_from_s3(s3_client, bucket, key, logger=None):
    """
    Loads a sparse matrix from S3.

    Args:
        s3_client (boto3.client): Boto3 S3 client.
        bucket (str): S3 bucket name.
        key (str): S3 key for the matrix.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        scipy.sparse.csr_matrix: Loaded sparse matrix.
    """
    if logger:
        logger.info(f"Loading sparse matrix from {bucket}/{key}...")

    response = s3_client.get_object(Bucket=bucket, Key=key)
    buffer = io.BytesIO(response['Body'].read())
    
    matrix = sparse.load_npz(buffer)

    if logger:
        logger.info("Sparse matrix loaded successfully.")
        
    return matrix


def load_dataframe_from_s3(s3_client, bucket, key, logger=None):
    """
    Loads a DataFrame from S3.

    Args:
        s3_client (boto3.client): Boto3 S3 client.
        bucket (str): S3 bucket name.
        key (str): S3 key for the DataFrame.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if logger:
        logger.info(f"Loading DataFrame from {bucket}/{key}...")

    response = s3_client.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(io.BytesIO(response['Body'].read()))

    if logger:
        logger.info("DataFrame loaded successfully.")
        
    return df


def get_top_popular_products(df, logger=None):
    """
    Retrieves the top 10 popular products from the DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing transaction data.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        list: List of the top 10 popular products.
    """
    top_products = df['CodigoProductoCorto_'].value_counts().index[:10].tolist()

    if logger:
        logger.info("Top 10 popular products identified.")
        
    return top_products


def encode_users(sample_users, user_id_to_encoded, logger=None):
    """
    Encodes user IDs using a provided encoder dictionary.

    Args:
        sample_users (list): List of original user IDs.
        user_id_to_encoded (dict): Dictionary mapping user IDs to encoded values.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: Array of encoded user IDs and encoding time.
    """
    start_time = time.time()
    encoded_sample_users = [user_id_to_encoded.get(user, -1) for user in sample_users]
    encoding_time = time.time() - start_time

    if logger:
        logger.info(f"Encoded {len(sample_users)} users in {encoding_time:.2f} seconds.")
        
    return np.array(encoded_sample_users), encoding_time


def predict_for_user(model, user_id, item_ids, item_features, logger=None):
    """
    Generates predictions for a specific user.

    Args:
        model (LightFM): Trained LightFM model.
        user_id (int): Encoded user ID.
        item_ids (np.ndarray): Array of item IDs.
        item_features (scipy.sparse.csr_matrix): Item feature matrix.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        np.ndarray: Prediction scores for the user.
    """
    user_id_array = np.repeat(user_id, len(item_ids))
    scores = model.predict(user_id_array, item_ids, item_features=item_features)

    if logger:
        logger.info(f"Predictions made for user ID {user_id}.")
        
    return scores

def generate_recommendations_for_user(user_id, orig_user_id, model, item_ids, item_features, item_id_to_encoded, top_popular_products, item_id_to_original, logger=None):
    """
    Generates recommendations for a specific user.

    Args:
        user_id (int): Encoded user ID.
        orig_user_id (int): Original user ID.
        model (LightFM): Trained LightFM model.
        item_ids (np.ndarray): Array of item IDs.
        item_features (scipy.sparse.csr_matrix): Matrix of item features.
        item_id_to_encoded (dict): Dictionary mapping item IDs.
        top_popular_products (list): List of top popular products.
        item_id_to_original (np.ndarray): Array of original item codes.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: Original user ID and list of recommended items.
    """
    if user_id == -1:
        if logger:
            logger.info(f"User ID {orig_user_id} not found. Recommending top popular products.")
        top_items = top_popular_products
    else:
        scores = predict_for_user(model, user_id, item_ids, item_features, logger=logger)
        top_items = item_id_to_original[np.argsort(-scores)[:10]]

    return orig_user_id, top_items


def generate_recommendations(encoded_sample_users, sample_users, model, item_ids, item_features, item_id_to_encoded, top_popular_products, logger=None):
    """
    Generates recommendations for a list of users.

    Args:
        encoded_sample_users (np.ndarray): Array of encoded user IDs.
        sample_users (list): List of original user IDs.
        model (LightFM): Trained LightFM model.
        item_ids (np.ndarray): Array of item IDs.
        item_features (scipy.sparse.csr_matrix): Matrix of item features.
        item_id_to_encoded (dict): Dictionary mapping item IDs.
        top_popular_products (list): List of top popular products.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: Dictionary with user recommendations and prediction time.
    """
    if logger:
        logger.info("Generating recommendations for users...")

    recommendations = []
    start_time = time.time()
    item_id_to_original = np.array(list(item_id_to_encoded.keys()))
    item_ids_array = np.array(list(item_id_to_encoded.values()))

    for user_id, orig_user_id in zip(encoded_sample_users, sample_users):
        result = generate_recommendations_for_user(
            user_id, orig_user_id, model, item_ids_array, item_features,
            item_id_to_encoded, top_popular_products, item_id_to_original, logger=logger
        )
        recommendations.append(result)

    prediction_time = time.time() - start_time
    recommendations_dict = {user: items for user, items in recommendations}

    if logger:
        logger.info(f"Generated recommendations in {prediction_time:.2f} seconds.")

    return recommendations_dict, prediction_time


def find_long_code(short_code, sub_codes, logger=None):
    """
    Finds the long code based on a short code.

    Args:
        short_code (str): Short code.
        sub_codes (dict): Dictionary of sub-codes by length.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        str: Corresponding long code if found, else original short code.
    """
    for length in [7, 6, 5, 4]:
        sub_code = short_code[:length]
        if sub_code in sub_codes[length]:
            if logger:
                logger.info(f"Matched short code {short_code} to long code {sub_codes[length][sub_code]}.")
            return sub_codes[length][sub_code]

    if logger:
        logger.warning(f"No match found for short code {short_code}.")
    return short_code


def process_recommendations(row, sub_codes, logger=None):
    """
    Applies `find_long_code` to a list of short codes.

    Args:
        row (tuple): Tuple with user ID and list of short codes.
        sub_codes (dict): Dictionary of sub-codes.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: User ID and list of corresponding long codes.
    """
    identificacion, codigos_cortos = row
    codigos_largos = [find_long_code(codigo, sub_codes, logger=logger) for codigo in codigos_cortos]

    if logger:
        logger.info(f"Processed recommendations for user {identificacion}.")
    return identificacion, codigos_largos
    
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
    """
    Main function to execute the full recommendation system pipeline.

    Args:
        mode (str): Execution mode, either 'test' or 'prod'. Defaults to 'test'.
        enable_logging (bool): Enable or disable logging. Defaults to True.
    """
    # Set up the logger
    logger = setup_logging(enable_logging)
    logger.info(f"Starting the process in '{mode}' mode.")

    # Configure bucket and query based on the mode
    if mode == 'test':
        bucket_name = 'your-s3-bucket-test'
        query_usuarios_rfm = """
            SELECT identificacion_compress FROM files_db.clientes_rfm LIMIT 10;
        """
    elif mode == 'prod':
        bucket_name = 'your-s3-bucket'
        query_usuarios_rfm = """
            SELECT identificacion_compress FROM files_db.clientes_rfm;
        """
    else:
        logger.error(f"Invalid mode: {mode}. Use 'test' or 'prod'.")
        raise ValueError("Mode must be either 'test' or 'prod'.")

    database = "your_database"
    output_location = "s3://your-athena-results-bucket/"
    s3_client = boto3.client('s3')

    '''# Load model parameters from S3
    params_key = 'models/recomendation_system/parameters_training/model_params.json'
    response = s3_client.get_object(Bucket=bucket_name, Key=params_key)
    model_params = json.load(io.BytesIO(response['Body'].read()))
    logger.info("Model parameters loaded from S3.")'''
    
    # Reemplaza tu bloque anterior con esto:

    params_prefix = 'models/recomendation_system/parameters_training'
    
    # Obtener el archivo de parámetros más reciente o el por defecto
    params_key = get_latest_params_file(
        s3_client, bucket_name, params_prefix, logger=logger
    )
    
    # Cargar los parámetros desde S3
    response = s3_client.get_object(Bucket=bucket_name, Key=params_key)
    model_params = json.load(io.BytesIO(response['Body'].read()))
    logger.info(f"Model parameters loaded from: {params_key}")

    
    
    supported_params = {key: model_params[key] for key in model_params if key not in ['epochs', 'num_threads']}

    
    # Initialize LightFM model
    model = LightFM(**supported_params)
    
    logger.info("LightFM model initialized.")

    # Load interactions and item features from S3
    prefix_interacciones = 'predictions/recomendation_system/interactions'
    interactions_key = f'{prefix_interacciones}/interactions.npz'
    item_features_key = f'{prefix_interacciones}/item_features.npz'

    interactions = load_sparse_matrix_from_s3(s3_client, bucket_name, interactions_key)
    item_features = load_sparse_matrix_from_s3(s3_client, bucket_name, item_features_key)
    
    logger.info("Interactions and item features loaded from S3.")
    
    #-----------------------------------------------------------------------------------
    logger.info("Completed the  LightFM model...")
    model.fit(interactions, item_features=item_features, 
              epochs=model_params['epochs'], 
              num_threads=model_params['num_threads'])
    logger.info("Model trained successfully.")
     #-----------------------------------------------------------------------------------
    # Query for users to generate predictions
    users_ids_df = get_athena_query_results(query_usuarios_rfm, "files_db", output_location, logger=logger)
    users_ids = users_ids_df['identificacion_compress'].astype(str).tolist()
    logger.info(f"Loaded {len(users_ids)} user IDs for predictions.")

    # Encode user IDs
    encoded_sample_users, encoding_time = encode_users(users_ids, {})
    logger.info(f"User encoding completed in {encoding_time:.2f} seconds.")

    # Get top popular products from dataset
    df_model_key = f'predictions/recomendation_system/dataset_input/dataset_input_{datetime.now().strftime("%Y-%m")}.csv'
    df_model = load_dataframe_from_s3(s3_client, bucket_name, df_model_key)
    top_popular_products = get_top_popular_products(df_model)
    
    prefix_encoders = 'predictions/recomendation_system/encoders'
    user_id_to_encoded, item_id_to_encoded = load_model_from_s3(s3_client, bucket_name, prefix_encoders)

    # Generate recommendations
    item_ids = np.array(list(item_id_to_encoded.values()))
    recommendations_dict, prediction_time = generate_recommendations(
        encoded_sample_users, users_ids, model, item_ids, item_features, 
        item_id_to_encoded, top_popular_products
    )
    logger.info(f"Predictions completed in {prediction_time:.2f} seconds.")

    # Convert recommendations to DataFrame
    df_recommendations = pd.DataFrame(list(recommendations_dict.items()), columns=['Identificacion', 'Recomendaciones'])

    # Save recommendations to S3
    s3_path_resultados_modelo = f'{bucket_name}/predictions/recomendation_system/results_model'
    model_results_name = f'model_results_{datetime.now().strftime("%Y-%m")}'
    save_dataframe_to_s3(s3_client, df_recommendations, s3_path_resultados_modelo, model_results_name, logger=logger)

    # Load active products from Athena
    query_productos_digital = """
        SELECT * FROM files_db.productos_digital WHERE estado = 'Activo'
    """
    bd_filter = get_athena_query_results(query_productos_digital, "files_db", output_location, logger=logger)
    logger.info('Active products loaded successfully.')

    # Generate sub-codes for product recommendations
    sub_codes = {length: bd_filter.set_index(bd_filter['referencia'].str[:length])['referencia'].to_dict()
                 for length in [7, 6, 5, 4]}

    # Process recommendations for each user
    recommendations_list = df_recommendations.explode('Recomendaciones').groupby('Identificacion')['Recomendaciones'].apply(list).reset_index()
    results = {identificacion: process_recommendations((identificacion, codigos), sub_codes) 
               for identificacion, codigos in recommendations_list.values}

    # Convert results to DataFrame
    #new_recommendations_df = pd.DataFrame(list(results.items()), columns=['Identificacion', 'Recomendaciones'])
        
    
    # Asegurar que las recomendaciones sean listas
    #new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(
    #lambda x: list(x) if isinstance(x, tuple) else x
    #)
    
    # Fijar el número máximo de recomendaciones
    MAX_RECOMMENDATIONS = 10
    
    # Ajustar las listas de recomendaciones para que todas tengan exactamente 10 elementos
    #new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(
    #    lambda x: (x + [np.nan] * MAX_RECOMMENDATIONS)[:MAX_RECOMMENDATIONS] if isinstance(x, list) else [np.nan] * MAX_RECOMMENDATIONS
    #)
    
    # Expandir las recomendaciones en columnas
    #recommendations_expanded = pd.DataFrame(
    #    new_recommendations_df['Recomendaciones'].to_list(),
    #    index=new_recommendations_df['Identificacion']
    #)
    
    # Asignar nombres a las columnas de las recomendaciones
    #recommendations_expanded.columns = [f'Recomendacion_{i+1}' for i in range(MAX_RECOMMENDATIONS)]
    
    # Restablecer el índice para que 'Identificacion' sea una columna
    #recommendations_expanded.reset_index(inplace=True)
    
    
    # Convertir los resultados de vuelta a DataFrame
    new_recommendations_df = pd.DataFrame(list(results.items()), columns=['Identificacion', 'Recomendaciones'])
    
    # Asegurarse de que cada lista de recomendaciones tenga la misma longitud (rellenar con NaN si es necesario)
    max_recommendations_length = new_recommendations_df['Recomendaciones'].apply(len).max()
    #new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(lambda x: x + [np.nan] * (max_recommendations_length - len(x)))

    
    # Asegúrate de que todas las recomendaciones sean listas antes de realizar la concatenación
    new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(lambda x: list(x) if isinstance(x, tuple) else x)
    
    # Asegurarse de que cada lista de recomendaciones tenga la misma longitud (rellenar con NaN si es necesario)
    #max_recommendations_length = new_recommendations_df['Recomendaciones'].apply(len).max()
    new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(lambda x: x + [np.nan] * (MAX_RECOMMENDATIONS - len(x)) if isinstance(x, list) else x)
    
    # Separar las recomendaciones en columnas
    recommendations_expanded = pd.DataFrame(new_recommendations_df['Recomendaciones'].tolist(), index=new_recommendations_df['Identificacion'])
    recommendations_expanded.columns = [f'Recomendacion_{i+1}' for i in range(recommendations_expanded.shape[1])]
    recommendations_expanded.reset_index(inplace=True)

    # Restablecer el índice para el DataFrame final
    #recommendations_expanded.reset_index(inplace=True)
    
    # Rellenar las listas para que todas tengan la misma longitud
    #new_recommendations_df['Recomendaciones'] = new_recommendations_df['Recomendaciones'].apply(
    #    lambda x: x + [np.nan] * (max_length - len(x)) if isinstance(x, list) else x
    #)
    
    # Expandir las recomendaciones en columnas
    #recommendations_expanded = pd.DataFrame(
    #    new_recommendations_df['Recomendaciones'].tolist(),
    #    index=new_recommendations_df['Identificacion']
    #)
    
    # Generar los nombres de las columnas de forma dinámica
    #recommendations_expanded.columns = [f'Recomendacion_{i+1}' for i in range(max_length)]
    
    # Restablecer el índice para el DataFrame final
    #recommendations_expanded.reset_index(inplace=True)
    
    
    # Save final results to S3
    s3_path_resultados_finales = f'{bucket_name}/predictions/recomendation_system/finals_results'
    final_results_name = f'final_results_{datetime.now().strftime("%Y-%m")}'
    save_dataframe_to_s3(s3_client, recommendations_expanded, s3_path_resultados_finales, final_results_name, logger=logger)

    logger.info("Process completed successfully.")

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    enable_logging = sys.argv[2].lower() == 'true' if len(sys.argv) > 2 else True
    main(mode, enable_logging)
