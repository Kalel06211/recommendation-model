# -*- coding: utf-8 -*-


"""
Training Script for LightFM Model with Hyperparameter Optimization using Optuna

This script trains the LightFM model, optimizes hyperparameters using Optuna,
and saves the best parameters to S3 as a JSON file.

Author: Kevin L.
Date: 2024-10-21
"""

#python training_model.py 'test'   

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
import optuna
import logging

def setup_logging(enable_logging: bool) -> logging.Logger:
    """
    Configures logging for the script.

    Args:
        enable_logging (bool): Enable or disable logging.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO if enable_logging else logging.ERROR,
                        format='%(asctime)s - %(levelname)s - %(message)s')
    return logger

def load_dataframe_from_s3(s3_client, bucket, key, logger=None) -> pd.DataFrame:
    """
    Loads a DataFrame from S3.

    Args:
        s3_client: Boto3 S3 client instance.
        bucket (str): S3 bucket name.
        key (str): S3 key of the file.
        logger (logging.Logger): Optional logger for logging.

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if logger:
        logger.info(f"Loading DataFrame from {bucket}/{key}...")
    response = s3_client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(response['Body'].read()))

def save_best_params_to_s3(s3_client, params: dict, s3_path: str, file_name: str, logger=None):
    """
    Saves the best hyperparameters as a JSON file to S3.

    Args:
        s3_client: Boto3 S3 client instance.
        params (dict): Dictionary of best hyperparameters.
        s3_path (str): S3 path to save the JSON file.
        file_name (str): Name of the JSON file.
        logger (logging.Logger): Optional logger for logging.
    """
    json_buffer = io.StringIO()
    json.dump(params, json_buffer)
    bucket, prefix = s3_path.split('/', 1)
    s3_client.put_object(Bucket=bucket, Key=f'{prefix}/{file_name}.json', Body=json_buffer.getvalue())
    if logger:
        logger.info(f"Best parameters saved to S3 at {s3_path}/{file_name}.json")

def main(mode: str = 'test', enable_logging: bool = True):
    """
    Main function to train and optimize the LightFM model.

    Args:
        mode (str): Execution mode ('test' or 'prod').
        enable_logging (bool): Enable or disable logging.
    """
    # Configure logger
    logger = setup_logging(enable_logging)
    logger.info(f"Starting training and optimization process in '{mode}' mode.")

    # Define S3 paths based on mode
    bucket_name = 'your-s3-bucket-test' if mode == 'test' else 'your-s3-bucket'
    s3_path_parameters = f'{bucket_name}/models/recomendation_system/parameters_training'
    s3_client = boto3.client('s3')

    # Load dataset from S3
    now = datetime.now()
    dataset_key = f'predictions/recomendation_system/dataset_input/dataset_input_{now.strftime("%Y-%m")}.csv'
    df_model = load_dataframe_from_s3(s3_client, bucket_name, dataset_key, logger=logger)

    # Create and configure dataset
    dataset = Dataset()
    dataset.fit(
        users=df_model['user_id'].unique(),
        items=df_model['item_id'].unique(),
        item_features=pd.concat([
            df_model['Lineaproducto_und'],
            df_model['UnidadNegocio'],
            df_model['GeneroProducto'],
            df_model['GamaColor']
        ]).unique()
    )

    # Split data into train and test sets by user
    train_users, test_users = train_test_split(df_model['user_id'].unique(), test_size=0.3, random_state=73)
    train_data = df_model[df_model['user_id'].isin(train_users)]
    test_data = df_model[df_model['user_id'].isin(test_users)]

    # Build interactions and item features
    interactions_train, _ = dataset.build_interactions([
        (row['user_id'], row['item_id'], row['Prod_rank']) for _, row in train_data.iterrows()
    ])
    interactions_test, _ = dataset.build_interactions([
        (row['user_id'], row['item_id'], row['Prod_rank']) for _, row in test_data.iterrows()
    ])
    item_features = dataset.build_item_features([
        (row['item_id'], [row['Lineaproducto_und'], row['UnidadNegocio'], row['GeneroProducto'], row['GamaColor']])
        for _, row in df_model.iterrows()
    ])

    print(f"Train interactions: {interactions_train.shape}, Test interactions: {interactions_test.shape}")

    # Define the Optuna objective function
    def objective(trial):
        """
        Objective function for Optuna to optimize hyperparameters.

        Args:
            trial: Optuna trial object.

        Returns:
            float: AUC score of the model.
        """
        no_components = trial.suggest_int('no_components', 10, 300)
        learning_rate = trial.suggest_loguniform('learning_rate', 1e-4, 1e-1)
        user_alpha = trial.suggest_loguniform('user_alpha', 1e-6, 1e-2)
        item_alpha = trial.suggest_loguniform('item_alpha', 1e-6, 1e-2)
        epochs = trial.suggest_int('epochs', 5, 20)
        loss = trial.suggest_categorical('loss', ['warp', 'bpr'])
        num_threads = trial.suggest_int('num_threads', 4, 20)

        # Train the model with the suggested parameters
        model = LightFM(no_components=no_components, learning_rate=learning_rate,
                        user_alpha=user_alpha, item_alpha=item_alpha, loss='warp')
        model.fit(interactions_train, item_features=item_features, epochs=epochs, num_threads=16)

        # Evaluate the model using AUC
        auc = auc_score(model, interactions_test, item_features=item_features).mean()
        return auc

    # Create an Optuna study and optimize hyperparameters
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)

    # Log the best parameters and save them to S3
    best_params = study.best_trial.params
    best_params["random_state"] = 73
    
    logger.info(f"Best trial: {study.best_trial.value}, Params: {best_params}")

    # Save the best parameters as a JSON file to S3
    best_params_file = f'best_params_{now.strftime("%Y-%m-%d")}'
    save_best_params_to_s3(s3_client, best_params, s3_path_parameters, best_params_file, logger=logger)

    logger.info("Training and optimization process completed successfully.")

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    enable_logging = sys.argv[2].lower() == 'true' if len(sys.argv) > 2 else True
    main(mode, enable_logging)
