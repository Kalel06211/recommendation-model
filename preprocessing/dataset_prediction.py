'''
Dataset Prediction Script for LightFM Model Preprocessing

This script prepares the data for predictions and saves it to S3 as a CSV file.

Author: Kevin L.
Date: 2024-10-21
'''

# -*- coding: utf-8 -*- salidas ok 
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
    Executes an Athena query and returns the results as a DataFrame.

    Args:
        query (str): SQL query to execute.
        database (str): Athena database to use.
        output_location (str): S3 path to store query results.
        region_name (str): AWS region name for Athena. Defaults to 'us-east-1'.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: Query results as a DataFrame.
    """
    client = boto3.client('athena', region_name=region_name)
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
        logger.error(f"Query failed with status: {status}")
        raise Exception(f"Query failed or was cancelled with status: {status}")

    bucket = output_location.split('/')[2]
    key = '/'.join(output_location.split('/')[3:]) + f"{query_execution_id}.csv"
    obj = boto3.client('s3').get_object(Bucket=bucket, Key=key)
    logger.info('Athena query completed. Loading results...')
    return pd.read_csv(io.BytesIO(obj['Body'].read()), encoding='utf-8')
    
def save_sparse_matrices_to_s3(s3_client,bucket_name, prefix, interactions, item_features):
    interactions_buffer = io.BytesIO()
    item_features_buffer = io.BytesIO()
    
    sparse.save_npz(interactions_buffer, interactions)
    sparse.save_npz(item_features_buffer, item_features)
    
    interactions_buffer.seek(0)
    item_features_buffer.seek(0)
    
    s3_client.put_object(Bucket=bucket_name, Key=f'{prefix}/interactions.npz', Body=interactions_buffer)
    s3_client.put_object(Bucket=bucket_name, Key=f'{prefix}/item_features.npz', Body=item_features_buffer)
    
    print("Interactions saved in: ", bucket_name+prefix)

def save_pickle_to_s3(s3_client, obj, bucket, key, logger=None):
    """
    Saves a Python object as a pickle file to an S3 bucket.

    Args:
        s3_client: Boto3 S3 client.
        obj: Python object to serialize and save.
        bucket (str): S3 bucket name.
        key (str): S3 key for the pickle file.
        logger (logging.Logger): Logger instance for logging messages.
    """
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    buffer.seek(0)
    s3_client.upload_fileobj(buffer, bucket, key)
    logger.info(f"Pickle object saved to S3 at {bucket}/{key}.")

def save_dataframe_to_s3(s3_client, df, s3_path, file_name, logger=None):
    """
    Saves a DataFrame to S3 as a CSV.

    Args:
        s3_client: Boto3 S3 client.
        df (pd.DataFrame): DataFrame to save.
        s3_path (str): S3 path where the DataFrame will be saved.
        file_name (str): Name of the file to be saved.
        logger (logging.Logger): Logger instance for logging messages.
    """
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    bucket, prefix = s3_path.split('/', 1)
    s3_client.put_object(Bucket=bucket, Key=f'{prefix}/{file_name}.csv', Body=csv_buffer.getvalue())
    
    if logger:  # Validar si logger no es None
        logger.info(f"DataFrame saved to S3 at {s3_path}/{file_name}.csv")

def filter_data(df_combined, logger=None):
    """
    Filters the DataFrame based on predefined conditions.

    Args:
        df_combined (pd.DataFrame): DataFrame to filter.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: Filtered DataFrame.
    """
    logger.info("Applying filters to the data...")
    df_filtered = df_combined[df_combined['ValorProducto'] > 20000]
    df_filtered = df_filtered[df_filtered['Cantidad'] < 15]
    df_filtered['Identificacion'] = df_filtered['Identificacion'].astype(str)
    df_filtered = df_filtered[df_filtered['Identificacion'].str.len() >= 7]

    exclusion_terms = [
        'TAPABOCAS', 'BOLIGRAFO', 'PLANEADOR', 'AI37', 'ORGANIZADOR', 'LLAVERO', 
        'CINTURON', 'STICKER', 'ZAPATOS', 'EMPRENDIMIENTOS', 'HOME', 
        'DINAMICA COMERCIAL', 'NO DEFINIDO'
    ]
    
    for term in exclusion_terms:
        df_filtered = df_filtered[~df_filtered['NombreProducto'].str.contains(term, na=False)]
        #df_filtered = df_filtered[~df_filtered['UnidadNegocioExcel'].str.contains(term, na=False)]
        df_filtered = df_filtered[~df_filtered['UnidadNegocio'].str.contains(term, na=False)] # Ajustar de acuerdo al campo que dejará Juan Diego
    
    df_filtered = df_filtered.reset_index(drop=True)
   
    logger.info("Applying additional transformations to the data...")    ######################-----------------------------------------------------------------------------------------------------------------------------------------------
    
    df_filtered['CodigoProductoCorto'] = df_filtered['CodigoProductoLargo'].str.split('-').str[0]
    df_filtered['ValorProducto_1'] = df_filtered['ValorProducto'] / df_filtered['Cantidad']
    df_filtered = df_filtered[df_filtered['ValorProducto_1'] > 20000]
    
    df_filtered['Prod_rank'] = df_filtered['ValorProducto_1']
    
    df_filtered['Prod_rank'] = np.where(df_filtered['Prod_rank'] <=70000, 0, df_filtered['Prod_rank'])
    df_filtered['Prod_rank'] = np.where((df_filtered['Prod_rank'] >70000) & (df_filtered['Prod_rank'] <= 120000), 1, df_filtered['Prod_rank'])
    df_filtered['Prod_rank'] = np.where((df_filtered['Prod_rank'] > 120000) & (df_filtered['Prod_rank'] <= 180000), 2, df_filtered['Prod_rank'])
    df_filtered['Prod_rank'] = np.where((df_filtered['Prod_rank'] > 180000) & (df_filtered['Prod_rank'] <= 250000), 3, df_filtered['Prod_rank'])
    df_filtered['Prod_rank'] = np.where(df_filtered['Prod_rank'] >250000, 4, df_filtered['Prod_rank'])
    df_filtered['Prod_rank'] = df_filtered['Prod_rank'].astype(int)
    
    return df_filtered
    

def create_model_data(df_filtered, logger=None):
    """
    Creates the final DataFrame for the recommendation model.

    Args:
        df_filtered (pd.DataFrame): Filtered DataFrame.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: Final DataFrame for the model.
    """
    logger.info("Preparing model data...")
    
    df_model = df_filtered.copy()
    df_model['CodigoProductoCorto_'] = df_model['CodigoProductoLargo'].str[:7]
    df_model['Lineaproducto_und'] = df_model['UnidadNegocio'] + "_" + df_model["LineaProducto"]

    
    logger.info(f"Model data prepared with {df_model['CodigoProductoCorto_'].nunique()} unique products.")
    
    df_model = df_model[[
        "Identificacion", "CodigoProductoCorto_", "Prod_rank", "FechaTransaccion",
        'UnidadNegocio', 'Lineaproducto_und', 
        'GeneroProducto', 'GamaColor'
    ]]
    
    
    return df_model

def encode_users_items(df, s3_client, bucket_name, logger=None):
    """
    Encodes users and items and saves encoders to S3.

    Args:
        df (pd.DataFrame): DataFrame with user and item data.
        s3_client: Boto3 S3 client.
        bucket_name (str): S3 bucket name for saving encoders.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        pd.DataFrame: DataFrame with encoded users and items.
    """
    logger.info("Encoding users and items...")
    
    # Codificar los usuarios usando pandas
    unique_users = pd.DataFrame(df['Identificacion'].unique(), columns=['user_id'])
    unique_users['encoded_user_id'] = unique_users['user_id'].astype('category').cat.codes
    user_id_to_encoded = dict(zip(unique_users['user_id'], unique_users['encoded_user_id']))
    df['user_id'] = df['Identificacion'].map(user_id_to_encoded)

    # Codificar los ítems usando pandas
    unique_items = pd.DataFrame(df['CodigoProductoCorto_'].unique(), columns=['item_id'])
    unique_items['encoded_item_id'] = unique_items['item_id'].astype('category').cat.codes
    item_id_to_encoded = dict(zip(unique_items['item_id'], unique_items['encoded_item_id']))
    df['item_id'] = df['CodigoProductoCorto_'].map(item_id_to_encoded)
    
    user_encoder_key = 'predictions/recomendation_system/encoders/user_encoder.pkl'
    item_encoder_key = 'predictions/recomendation_system/encoders/item_encoder.pkl'
    
    save_pickle_to_s3(s3_client, user_id_to_encoded, bucket_name, user_encoder_key, logger=logger)
    save_pickle_to_s3(s3_client,item_id_to_encoded, bucket_name, item_encoder_key, logger=logger)

    logger.info("Users and items encoded successfully.")
    
    
    return df

def build_dataset(df, logger=None):
    """
    Creates and configures a dataset for LightFM.

    Args:
        df (pd.DataFrame): DataFrame containing user and product data.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        Dataset: Configured LightFM dataset.
    """
    logger.info("Building the dataset for LightFM...")
    dataset = Dataset()
    dataset.fit(
        users=df['user_id'].unique(),
        items=df['item_id'].unique(),
        item_features=pd.concat([
            df['Lineaproducto_und'],
            df['UnidadNegocio'],
            df['GeneroProducto'],
            df['GamaColor']
        ]).unique()
    )
    logger.info("Dataset created successfully.")
    return dataset

def build_interactions_and_features(dataset, df, logger=None):
    """
    Builds interaction and feature matrices for LightFM.

    Args:
        dataset (Dataset): Configured LightFM dataset.
        df (pd.DataFrame): DataFrame with user and product data.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        tuple: A tuple containing interaction and feature matrices.
    """
    logger.info("Building interactions and item features...")
    interactions, _ = dataset.build_interactions([
        (row['user_id'], row['item_id'], row['Prod_rank']) 
        for index, row in df.iterrows()
    ])

    item_features = dataset.build_item_features([
        (
            row['item_id'], 
            [row['Lineaproducto_und'], row['UnidadNegocio'], row['GeneroProducto'], row['GamaColor']]
        ) 
        for index, row in df.iterrows()
    ])

    logger.info("Interactions and features built successfully.")
    return interactions, item_features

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
        query = """
        SELECT * FROM (
        -- TRANSACCIONES DE TIENDAS
        SELECT 
            CAST(FVP.num_factura AS VARCHAR) AS Factura, 
            CAST(FVP.cant_unidades_vendidas AS DOUBLE) AS Cantidad, 
            'NO DEFINIDO' AS MedioPago,
            CAST(VDECF.sk_estructura_canal AS VARCHAR) AS NombreTienda,
            VDECF."código_estructura_canal" AS IdPV,
            CAST(DC.id_sucursal AS VARCHAR) AS Identificacion, 
            CAST(DF.id_fecha AS DATE) AS FechaTransaccion, 
            DP.id_producto_largo AS CodigoProductoLargo, 
            FVP.valor_precio_bruto_ml AS ValorProducto, 
            FVP.valor_venta_neta_ml AS ValorVentaNeta,
            VDECF.canal,
            DE.nm_empresa AS NombreEmpresa,
            'FactVentasPos' AS Origen,
            FVP.sk_hora AS Hora,
            DP.ds_nivel_ppal_producto AS DsNivelPpalProducto,
            DP.ds_unidad_negocio_old AS UnidadNegocio,
            DP.ds_linea_producto AS LineaProducto,
            DP.ds_genero AS GeneroProducto,
            DP.ds_gama_color_producto AS GamaColor,
            DP.ds_producto_largo AS NombreProducto
        FROM your_database.fact_ventas_pos FVP 
        LEFT JOIN your_database.dim_fecha DF ON FVP.sk_fecha_venta_pos = DF.sk_fecha 
        LEFT JOIN your_database.dim_empresa DE ON FVP.sk_empresa = DE.sk_empresa 
        LEFT JOIN your_database.vw_dim_estructura_canal_franquicias VDECF ON FVP.sk_estructura_canal = VDECF.sk_estructura_canal
        LEFT JOIN your_database.vw_dim_estructura_canal VDEC ON FVP.sk_centro_costo = VDEC.sk_centro_costo
        LEFT JOIN your_database.dim_producto DP ON FVP.sk_producto = DP.sk_producto 
        LEFT JOIN your_database.dim_cliente DC ON FVP.sk_cliente = DC.sk_cliente 
        WHERE VDEC."seg1._canal" NOT IN ('E-COMMERCE', 'MARKETPLACE', 'VENTAS X WHATSAPP')
            AND (
                DP.cod_nivel_ppal_producto = '01'
                OR (DP.ds_nivel_ppal_producto = 'SERVICIOS' AND DP.id_producto_largo LIKE 'DC%')
                OR (DP.ds_nivel_ppal_producto = 'OTROS' AND DP.id_producto_largo LIKE 'AI37-00%')
            )
            AND FVP.isomnichannel <> 1
            AND DP.cod_marca  <> '08'
            AND DP.ds_marca  <> 'TOPARA'
    
        UNION ALL
    
        -- TRANSACCIONES DE DIGITAL
        SELECT  
            CAST(VCP.num_factura AS VARCHAR) AS Factura,
            CAST(VCP.cant_unidades_vendidas AS DOUBLE) AS Cantidad,
            'NO DEFINIDO' AS MedioPago,
            CAST(VDEC."seg1._canal" AS VARCHAR) AS NombreTienda,
            VDEC."código_estructura_canal" AS IdPV,
            CAST(DC.id_sucursal AS VARCHAR) AS Identificacion,
            CAST(DF.id_fecha AS DATE) AS FechaTransaccion, 
            DP.id_producto_largo AS CodigoProductoLargo,
            VCP.valor_precio_bruto_ml AS ValorProducto,
            VCP.valor_venta_neta_ml AS ValorVentaNeta,
            VDEC.canal,
            DE.nm_empresa AS NombreEmpresa,
            'FactVentas' AS Origen,
            VCP.sk_hora AS Hora,
            DP.ds_nivel_ppal_producto AS DsNivelPpalProducto,
            DP.ds_unidad_negocio_old AS UnidadNegocio,
            DP.ds_linea_producto AS LineaProducto,
            DP.ds_genero AS GeneroProducto,
            DP.ds_gama_color_producto AS GamaColor,
            DP.ds_producto_largo AS NombreProducto
        FROM your_database.fact_ventas VCP
        LEFT JOIN your_database.dim_fecha DF ON VCP.sk_fecha_facturacion = DF.sk_fecha 
        LEFT JOIN your_database.dim_empresa DE ON VCP.sk_empresa = DE.sk_empresa
        LEFT JOIN your_database.vw_dim_estructura_canal VDEC ON VCP.sk_centro_costo = VDEC.sk_centro_costo
        LEFT JOIN your_database.dim_cliente DC ON VCP.sk_cliente = DC.sk_cliente
        LEFT JOIN your_database.dim_producto DP ON VCP.sk_producto = DP.sk_producto 
        WHERE VDEC."seg1._canal" IN ('E-COMMERCE', 'MARKETPLACE', 'VENTAS X WHATSAPP')
            AND VCP.num_pedido_venta IS NOT NULL
            AND VCP.num_pedido_venta <> '' 
            AND (
                DP.cod_nivel_ppal_producto = '01'
                OR (DP.ds_nivel_ppal_producto = 'SERVICIOS' AND DP.id_producto_largo LIKE 'DC%')
                OR (DP.ds_nivel_ppal_producto = 'OTROS' AND DP.id_producto_largo LIKE 'AI37-00%')
            )
            
            AND DP.cod_marca  <> '08'
            AND DP.ds_marca  <> 'TOPARA'
            
        ) AS CombinedResults
        LIMIT 5000;

        """
    elif mode == 'prod':
        bucket_name = 'your-s3-bucket'
        query = query.replace("LIMIT 5000", "")  # Elimina el límite en modo prod

    else:
        logger.error(f"Invalid mode: {mode}. Use 'test' or 'prod'.")
        raise ValueError("Mode must be either 'test' or 'prod'.")

    # Athena parameters
    database = "your_database"
    output_location = "s3://your-athena-results-bucket/"

    # Initialize S3 client
    s3_client = boto3.client('s3')

    # Get the current year-month for file naming
    now = datetime.now()
    year_month = now.strftime("%Y-%m")

    # Execute the Athena query
    try:
        df_combined = get_athena_query_results(query, database, output_location, logger=logger)
        logger.info("Data loaded from Athena successfully.")
    except Exception as e:
        logger.error(f"Failed to load data from Athena: {e}")
        raise

    # Filter the data
    df_filtered = filter_data(df_combined, logger=logger)

    # Create model data
    df_model = create_model_data(df_filtered, logger=logger)

    # Encode users and items, and save encoders to S3
    df_model = encode_users_items(df_model, s3_client, bucket_name, logger=logger)

    # Save the filtered DataFrame to S3
    s3_path_dataset_input = f'{bucket_name}/predictions/recomendation_system/dataset_input'
    dataset_input_name = f'dataset_input_{year_month}'
    save_dataframe_to_s3(s3_client, df_model, s3_path_dataset_input, dataset_input_name, logger=logger)

    # Build the LightFM dataset
    dataset = build_dataset(df_model, logger=logger)

    # Build interaction and item feature matrices
    interactions, item_features = build_interactions_and_features(dataset, df_model, logger=logger)

    # Save the sparse matrices to S3
    prefix_interactions = 'predictions/recomendation_system/interactions'
    save_sparse_matrices_to_s3(s3_client, bucket_name, prefix_interactions, interactions, item_features)

    logger.info("Process completed successfully.")

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    enable_logging = sys.argv[2].lower() == 'true' if len(sys.argv) > 2 else True

    main(mode, enable_logging)
