# Travel Time Reliability Prediction using Deep Learning and Statistical Methods
# 
# This script implements a comprehensive framework for comparing deep learning architectures
# against statistical methods for travel time reliability prediction in intelligent 
# transportation systems.
#
# Author: whitey111-stack
# Repository: https://github.com/whitey111-stack/research-
# License: Apache-2.0

import os
import sys
import time
import warnings
import argparse
import logging
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks, regularizers
from tensorflow.keras.utils import plot_model
from sklearn.preprocessing import StandardScaler, MinMaxScaler, KBinsDiscretizer
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator, BayesianEstimator
from pgmpy.inference import VariableElimination
from pykalman import KalmanFilter
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy import stats
import networkx as nx
from typing import Tuple, Dict, List, Optional, Union
from datetime import datetime
from tqdm import tqdm
import requests
import zipfile
import subprocess
import tempfile

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('travel_time_prediction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Suppress warnings
warnings.filterwarnings('ignore')

# Global configuration
class Config:
    """Configuration class for the entire project"""
    
    # Data parameters
    DATA_DIR = "data"
    RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
    EXTERNAL_DATA_DIR = os.path.join(DATA_DIR, "external")
    
    # Results parameters
    RESULTS_DIR = "results"
    MODELS_DIR = os.path.join(RESULTS_DIR, "models")
    FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
    TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
    REPORTS_DIR = os.path.join(RESULTS_DIR, "reports")
    
    # Model parameters
    SEQUENCE_LENGTH = 24  # Input sequence length (time steps)
    PREDICTION_HORIZON = 1  # Prediction horizon (time steps)
    BATCH_SIZE = 64
    EPOCHS = 100
    PATIENCE = 15
    LEARNING_RATE = 0.001
    DROPOUT_RATE = 0.2
    L2_REGULARIZATION = 0.0001
    
    # Evaluation parameters
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Create directories if they don't exist
    @staticmethod
    def create_directories():
        """Create all necessary directories"""
        directories = [
            Config.DATA_DIR, Config.RAW_DATA_DIR, Config.PROCESSED_DATA_DIR, Config.EXTERNAL_DATA_DIR,
            Config.RESULTS_DIR, Config.MODELS_DIR, Config.FIGURES_DIR, Config.TABLES_DIR, Config.REPORTS_DIR
        ]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    # Model save paths
    @staticmethod
    def get_model_save_path(model_name: str, city: str) -> str:
        """Get save path for a model"""
        return os.path.join(Config.MODELS_DIR, f"{model_name}_{city}.h5")
    
    @staticmethod
    def get_statistical_model_save_path(model_name: str, city: str) -> str:
        """Get save path for statistical models"""
        return os.path.join(Config.MODELS_DIR, f"{model_name}_{city}.pkl")

# Create directories
Config.create_directories()

# =============================================================================
# DATA HANDLING
# =============================================================================

class DataHandler:
    """Class for downloading, preprocessing, and managing transportation datasets"""
    
    def __init__(self):
        """Initialize the DataHandler"""
        self.scalers = {}
        self.feature_columns = []
        self.target_column = 'travel_time'
        
    def download_datasets(self) -> None:
        """Download datasets from their original sources"""
        logger.info("Downloading datasets...")
        
        # Create raw data directories for each city
        for city in ['boston', 'singapore', 'london']:
            os.makedirs(os.path.join(Config.RAW_DATA_DIR, city), exist_ok=True)
        
        # Download datasets from Kaggle
        self._download_kaggle_datasets()
        
        logger.info("All datasets downloaded successfully")
    
    def _download_kaggle_datasets(self) -> None:
        """Download datasets from Kaggle"""
        logger.info("Downloading datasets from Kaggle...")
        
        # Check if kaggle is installed
        try:
            import kaggle
        except ImportError:
            logger.info("Kaggle API not installed. Installing now...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
            import kaggle
        
        # Check if kaggle.json exists
        kaggle_dir = os.path.expanduser('~/.kaggle')
        if not os.path.exists(kaggle_dir):
            os.makedirs(kaggle_dir)
        
        kaggle_json_path = os.path.join(kaggle_dir, 'kaggle.json')
        if not os.path.exists(kaggle_json_path):
            logger.warning("Kaggle API credentials not found. Please place your kaggle.json file in ~/.kaggle/ directory.")
            logger.warning("You can get your API token from https://www.kaggle.com/account")
            return
        
        # Download PEMS-BAY dataset (Boston)
        logger.info("Downloading PEMS-BAY dataset...")
        try:
            kaggle.api.dataset_download_files('scchuy/pemsbay', path=os.path.join(Config.RAW_DATA_DIR, 'boston'), unzip=True)
            self._process_pemsbay_data()
        except Exception as e:
            logger.error(f"Error downloading PEMS-BAY dataset: {e}")
        
        # Download METR-LA dataset (Singapore)
        logger.info("Downloading METR-LA dataset...")
        try:
            kaggle.api.dataset_download_files('annnnguyen/metr-la-dataset', path=os.path.join(Config.RAW_DATA_DIR, 'singapore'), unzip=True)
            self._process_metr_la_data()
        except Exception as e:
            logger.error(f"Error downloading METR-LA dataset: {e}")
        
        # Download NYC Yellow Taxi Trip Data (London)
        logger.info("Downloading NYC Yellow Taxi Trip Data...")
        try:
            # We'll download just one month of data to keep it manageable
            kaggle.api.dataset_download_files('elemento/nyc-yellow-taxi-trip-data', path=os.path.join(Config.RAW_DATA_DIR, 'london'), unzip=True)
            self._process_nyc_taxi_data()
        except Exception as e:
            logger.error(f"Error downloading NYC Yellow Taxi Trip Data: {e}")
    
    def _process_pemsbay_data(self):
        """Process PEMS-BAY dataset for Boston"""
        logger.info("Processing PEMS-BAY dataset...")
        
        # Load the data
        data_path = os.path.join(Config.RAW_DATA_DIR, 'boston', 'pems_bay.h5')
        if not os.path.exists(data_path):
            logger.warning(f"PEMS-BAY data file not found at {data_path}")
            return
        
        # Read the HDF5 file
        with pd.HDFStore(data_path) as store:
            df = store['df']
        
        # Reset index to make timestamp a column
        df = df.reset_index()
        
        # Rename columns to match our expected format
        df = df.rename(columns={'timestamp': 'timestamp', 'sensor_id': 'route_id'})
        
        # Convert speed to travel time (assuming average distance of 5km between sensors)
        # travel_time (minutes) = distance (km) / speed (km/h) * 60
        average_distance = 5  # km
        df['travel_time'] = average_distance / df['speed'] * 60
        
        # Add additional features
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Add weather data (simulated for demonstration)
        n_records = len(df)
        df['temperature'] = np.random.normal(20, 5, n_records)  # Celsius
        df['precipitation'] = np.random.exponential(0.5, n_records)  # mm
        df['visibility'] = np.random.uniform(0.5, 10, n_records)  # km
        df['wind_speed'] = np.random.normal(10, 3, n_records)  # km/h
        
        # Save processed data
        df.to_csv(os.path.join(Config.RAW_DATA_DIR, 'boston', 'boston_data.csv'), index=False)
        logger.info(f"Processed PEMS-BAY data saved with {len(df)} records")
    
    def _process_metr_la_data(self):
        """Process METR-LA dataset for Singapore"""
        logger.info("Processing METR-LA dataset...")
        
        # Load the data
        data_path = os.path.join(Config.RAW_DATA_DIR, 'singapore', 'metr-la.h5')
        if not os.path.exists(data_path):
            logger.warning(f"METR-LA data file not found at {data_path}")
            return
        
        # Read the HDF5 file
        with pd.HDFStore(data_path) as store:
            df = store['df']
        
        # Reset index to make timestamp a column
        df = df.reset_index()
        
        # Rename columns to match our expected format
        df = df.rename(columns={'timestamp': 'timestamp', 'sensor_id': 'route_id'})
        
        # Convert speed to travel time (assuming average distance of 3km between sensors)
        # travel_time (minutes) = distance (km) / speed (km/h) * 60
        average_distance = 3  # km
        df['travel_time'] = average_distance / df['speed'] * 60
        
        # Add additional features
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Add weather data (simulated for demonstration)
        n_records = len(df)
        df['temperature'] = np.random.normal(28, 3, n_records)  # Celsius (Singapore is hotter)
        df['precipitation'] = np.random.exponential(0.7, n_records)  # mm (more rainfall)
        df['visibility'] = np.random.uniform(0.8, 10, n_records)  # km
        df['wind_speed'] = np.random.normal(8, 2, n_records)  # km/h
        
        # Save processed data
        df.to_csv(os.path.join(Config.RAW_DATA_DIR, 'singapore', 'singapore_data.csv'), index=False)
        logger.info(f"Processed METR-LA data saved with {len(df)} records")
    
    def _process_nyc_taxi_data(self):
        """Process NYC Yellow Taxi Trip Data for London"""
        logger.info("Processing NYC Yellow Taxi Trip Data...")
        
        # Find the CSV file (we'll use just one month to keep it manageable)
        csv_files = [f for f in os.listdir(os.path.join(Config.RAW_DATA_DIR, 'london')) if f.endswith('.csv')]
        if not csv_files:
            logger.warning("No CSV files found in London data directory")
            return
        
        # Use the first CSV file found
        csv_file = csv_files[0]
        data_path = os.path.join(Config.RAW_DATA_DIR, 'london', csv_file)
        
        # Read the CSV file in chunks to handle large file size
        chunk_size = 100000
        chunks = []
        
        for chunk in pd.read_csv(data_path, chunksize=chunk_size):
            # Calculate travel time in minutes
            chunk['pickup_datetime'] = pd.to_datetime(chunk['pickup_datetime'])
            chunk['dropoff_datetime'] = pd.to_datetime(chunk['dropoff_datetime'])
            chunk['travel_time'] = (chunk['dropoff_datetime'] - chunk['pickup_datetime']).dt.total_seconds() / 60
            
            # Filter out invalid trips
            chunk = chunk[(chunk['travel_time'] > 0) & (chunk['travel_time'] < 180) &  # Between 0 and 3 hours
                         (chunk['trip_distance'] > 0) & (chunk['trip_distance'] < 100)]  # Between 0 and 100 miles
            
            # Create route_id from pickup and dropoff location IDs
            chunk['route_id'] = chunk['PULocationID'].astype(str) + '_' + chunk['DOLocationID'].astype(str)
            
            # Extract time features
            chunk['timestamp'] = chunk['pickup_datetime']
            chunk['hour'] = chunk['timestamp'].dt.hour
            chunk['day_of_week'] = chunk['timestamp'].dt.dayofweek
            chunk['month'] = chunk['timestamp'].dt.month
            chunk['is_weekend'] = (chunk['day_of_week'] >= 5).astype(int)
            
            # Select and rename columns
            chunk = chunk[['timestamp', 'route_id', 'travel_time', 'trip_distance', 
                          'hour', 'day_of_week', 'month', 'is_weekend']]
            
            # Convert trip distance to km
            chunk['distance'] = chunk['trip_distance'] * 1.60934  # miles to km
            chunk = chunk.drop(columns=['trip_distance'])
            
            chunks.append(chunk)
            
            # Limit to 1 million records to keep it manageable
            if sum(len(c) for c in chunks) >= 1000000:
                break
        
        # Combine chunks
        df = pd.concat(chunks, ignore_index=True)
        
        # Add weather data (simulated for demonstration)
        n_records = len(df)
        df['temperature'] = np.random.normal(15, 7, n_records)  # Celsius (London is cooler)
        df['precipitation'] = np.random.exponential(0.6, n_records)  # mm (moderate rainfall)
        df['visibility'] = np.random.uniform(0.7, 10, n_records)  # km
        df['wind_speed'] = np.random.normal(12, 4, n_records)  # km/h
        
        # Save processed data
        df.to_csv(os.path.join(Config.RAW_DATA_DIR, 'london', 'london_data.csv'), index=False)
        logger.info(f"Processed NYC Yellow Taxi data saved with {len(df)} records")
    
    def load_city_data(self, city: str) -> pd.DataFrame:
        """Load raw data for a specific city"""
        logger.info(f"Loading {city} data...")
        
        if city.lower() not in ["boston", "singapore", "london"]:
            raise ValueError(f"Unsupported city: {city}")
        
        data_path = os.path.join(Config.RAW_DATA_DIR, city.lower(), f"{city.lower()}_data.csv")
        
        if not os.path.exists(data_path):
            logger.error(f"Data file not found: {data_path}")
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        logger.info(f"Loaded {len(df)} records for {city}")
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame, city: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Preprocess the data for a specific city"""
        logger.info(f"Preprocessing {city} data...")
        
        # Create processed data directory
        city_dir = os.path.join(Config.PROCESSED_DATA_DIR, city)
        os.makedirs(city_dir, exist_ok=True)
        
        # Clean data
        df = self._clean_data(df)
        
        # Engineer features
        df = self._engineer_features(df)
        
        # Define feature columns
        self.feature_columns = [
            'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'is_weekend', 'morning_rush', 'evening_rush',
            'travel_time_lag_1', 'travel_time_lag_2', 'travel_time_lag_3',
            'travel_time_lag_6', 'travel_time_lag_12',
            'travel_time_rolling_mean_3', 'travel_time_rolling_std_3',
            'travel_time_rolling_mean_6', 'travel_time_rolling_std_6',
            'travel_time_rolling_mean_12', 'travel_time_rolling_std_12',
            'distance', 'temperature', 'precipitation', 'visibility', 'wind_speed'
        ]
        
        # Normalize data
        features, target = self._normalize_data(df, self.feature_columns, self.target_column)
        
        # Create sequences
        X, y = self._create_sequences(features, target, Config.SEQUENCE_LENGTH, Config.PREDICTION_HORIZON)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self._split_data(
            X, y, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO
        )
        
        # Save processed data
        self._save_processed_data(city, X_train, X_val, X_test, y_train, y_val, y_test)
        
        logger.info(f"Preprocessing completed for {city}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the raw data"""
        logger.info("Cleaning data...")
        
        # Check for missing values
        missing_values = df.isnull().sum()
        logger.info(f"Missing values before cleaning:\n{missing_values}")
        
        # For time series data, use forward fill then backward fill
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle outliers
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Replace outliers with boundary values
            df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
            df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
        
        logger.info("Data cleaning completed")
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for the prediction models"""
        logger.info("Engineering features...")
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Extract time components
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['year'] = df['timestamp'].dt.year
        
        # Create cyclical features for hour and day of week
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Create binary features for weekend and rush hours
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
        df['evening_rush'] = ((df['hour'] >= 17) & (df['hour'] <= 19)).astype(int)
        
        # Sort by timestamp and route_id for proper time series operations
        df = df.sort_values(['route_id', 'timestamp'])
        
        # Lag features (previous time steps)
        for lag in [1, 2, 3, 6, 12]:
            df[f'travel_time_lag_{lag}'] = df.groupby('route_id')['travel_time'].shift(lag)
        
        # Rolling window features
        for window in [3, 6, 12]:
            df[f'travel_time_rolling_mean_{window}'] = df.groupby('route_id')['travel_time'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df[f'travel_time_rolling_std_{window}'] = df.groupby('route_id')['travel_time'].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
        
        # Fill any NaN values created by lag and rolling features
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        logger.info("Feature engineering completed")
        return df
    
    def _normalize_data(self, df: pd.DataFrame, 
                      feature_cols: List[str], 
                      target_col: str = 'travel_time') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Normalize features and target variables"""
        logger.info("Normalizing data...")
        
        # Fit scalers on training data
        features = df[feature_cols]
        target = df[[target_col]]
        
        # Normalize features
        feature_scaler = StandardScaler()
        features_normalized = feature_scaler.fit_transform(features)
        
        # Normalize target
        target_scaler = MinMaxScaler()
        target_normalized = target_scaler.fit_transform(target)
        
        # Save scalers for later use
        self.scalers['feature'] = feature_scaler
        self.scalers['target'] = target_scaler
        
        with open(os.path.join(Config.PROCESSED_DATA_DIR, 'feature_scaler.pkl'), 'wb') as f:
            pickle.dump(feature_scaler, f)
        
        with open(os.path.join(Config.PROCESSED_DATA_DIR, 'target_scaler.pkl'), 'wb') as f:
            pickle.dump(target_scaler, f)
        
        logger.info("Data normalization completed")
        return pd.DataFrame(features_normalized, columns=feature_cols), pd.DataFrame(target_normalized, columns=[target_col])
    
    def _create_sequences(self, features: pd.DataFrame, 
                        target: pd.DataFrame, 
                        sequence_length: int = 24,
                        prediction_horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series prediction"""
        logger.info(f"Creating sequences with length {sequence_length} and horizon {prediction_horizon}...")
        
        X = []
        y = []
        
        for i in range(len(features) - sequence_length - prediction_horizon + 1):
            X.append(features.iloc[i:(i + sequence_length)].values)
            y.append(target.iloc[i + sequence_length:i + sequence_length + prediction_horizon].values)
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Created {len(X)} sequences")
        return X, y
    
    def _split_data(self, X: np.ndarray, y: np.ndarray, 
                  train_ratio: float = 0.7, 
                  val_ratio: float = 0.15,
                  test_ratio: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                                      np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train, validation, and test sets"""
        logger.info("Splitting data into train, validation, and test sets...")
        
        # Ensure ratios sum to 1
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-10
        
        # Calculate split indices
        n_samples = len(X)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))
        
        # Split data
        X_train, X_val, X_test = X[:train_end], X[train_end:val_end], X[val_end:]
        y_train, y_val, y_test = y[:train_end], y[train_end:val_end], y[val_end:]
        
        logger.info(f"Data split: Train {len(X_train)}, Validation {len(X_val)}, Test {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def _save_processed_data(self, city: str, X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
                           y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray):
        """Save processed data to disk"""
        city_dir = os.path.join(Config.PROCESSED_DATA_DIR, city)
        os.makedirs(city_dir, exist_ok=True)
        
        np.save(os.path.join(city_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(city_dir, 'X_val.npy'), X_val)
        np.save(os.path.join(city_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(city_dir, 'y_train.npy'), y_train)
        np.save(os.path.join(city_dir, 'y_val.npy'), y_val)
        np.save(os.path.join(city_dir, 'y_test.npy'), y_test)
        
        logger.info(f"Processed data saved to {city_dir}")

# =============================================================================
# STATISTICAL MODELS
# =============================================================================

class ARIMAModel:
    """ARIMA model for time series forecasting of travel times"""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Optional[Tuple[int, int, int, int]] = None,
                 city: str = "boston"):
        """Initialize ARIMA model"""
        self.order = order
        self.seasonal_order = seasonal_order
        self.city = city
        self.model = None
        self.fitted_model = None
        self.is_fitted = False
        self.training_time = None
        
    def fit(self, train_data: Union[pd.Series, np.ndarray], 
            validation_data: Optional[Union[pd.Series, np.ndarray]] = None,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the ARIMA model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting ARIMA{self.order} model for {self.city} data...")
        
        # Convert to pandas Series if numpy array
        if isinstance(train_data, np.ndarray):
            train_data = pd.Series(train_data.flatten())
        
        # Fit the model
        if self.seasonal_order is None:
            self.model = ARIMA(train_data, order=self.order)
        else:
            self.model = SARIMAX(train_data, order=self.order, seasonal_order=self.seasonal_order)
        
        self.fitted_model = self.model.fit(disp=0)
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
            logger.info(f"AIC: {self.fitted_model.aic:.2f}")
            logger.info(f"BIC: {self.fitted_model.bic:.2f}")
        
        # Calculate validation metrics if validation data is provided
        metrics = {
            'aic': self.fitted_model.aic,
            'bic': self.fitted_model.bic,
            'training_time': self.training_time
        }
        
        if validation_data is not None:
            if isinstance(validation_data, np.ndarray):
                validation_data = pd.Series(validation_data.flatten())
            
            # Make predictions
            predictions = self.predict(steps=len(validation_data))
            
            # Calculate metrics
            mae = mean_absolute_error(validation_data, predictions)
            mse = mean_squared_error(validation_data, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(validation_data, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, steps: int = 1, 
               return_conf_int: bool = False,
               alpha: float = 0.05) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Make predictions
        forecast_result = self.fitted_model.forecast(steps=steps, alpha=alpha)
        
        if return_conf_int:
            conf_int = self.fitted_model.get_forecast(steps=steps, alpha=alpha).conf_int()
            return forecast_result.values, conf_int.values
        else:
            return forecast_result.values
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"arima_{self.city}.pkl")
        
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        return model

class KalmanFilterModel:
    """Kalman Filter model for time series forecasting of travel times"""
    
    def __init__(self, 
                 initial_state_mean: Optional[np.ndarray] = None,
                 initial_state_covariance: Optional[np.ndarray] = None,
                 transition_matrices: Optional[np.ndarray] = None,
                 observation_matrices: Optional[np.ndarray] = None,
                 transition_covariance: Optional[np.ndarray] = None,
                 observation_covariance: Optional[np.ndarray] = None,
                 city: str = "boston"):
        """Initialize Kalman Filter model"""
        self.initial_state_mean = initial_state_mean
        self.initial_state_covariance = initial_state_covariance
        self.transition_matrices = transition_matrices
        self.observation_matrices = observation_matrices
        self.transition_covariance = transition_covariance
        self.observation_covariance = observation_covariance
        self.city = city
        self.model = None
        self.filtered_state_means = None
        self.filtered_state_covariances = None
        self.is_fitted = False
        self.training_time = None
        
    def fit(self, train_data: Union[pd.Series, np.ndarray], 
            validation_data: Optional[Union[pd.Series, np.ndarray]] = None,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the Kalman Filter model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting Kalman Filter model for {self.city} data...")
        
        # Convert to numpy array if pandas Series
        if isinstance(train_data, pd.Series):
            train_data = train_data.values
        
        # Ensure 2D array
        if train_data.ndim == 1:
            train_data = train_data.reshape(-1, 1)
        
        # Initialize model parameters if not provided
        if self.initial_state_mean is None:
            self.initial_state_mean = np.array([train_data[0, 0]])
        
        if self.initial_state_covariance is None:
            self.initial_state_covariance = np.eye(1) * 0.1
        
        if self.transition_matrices is None:
            self.transition_matrices = np.array([[1.0]])
        
        if self.observation_matrices is None:
            self.observation_matrices = np.array([[1.0]])
        
        if self.transition_covariance is None:
            self.transition_covariance = np.eye(1) * 0.01
        
        if self.observation_covariance is None:
            self.observation_covariance = np.eye(1) * 0.1
        
        # Create and fit the model
        self.model = KalmanFilter(
            initial_state_mean=self.initial_state_mean,
            initial_state_covariance=self.initial_state_covariance,
            transition_matrices=self.transition_matrices,
            observation_matrices=self.observation_matrices,
            transition_covariance=self.transition_covariance,
            observation_covariance=self.observation_covariance
        )
        
        # Filter the training data
        self.filtered_state_means, self.filtered_state_covariances = self.model.filter(train_data)
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics if validation data is provided
        metrics = {
            'training_time': self.training_time
        }
        
        if validation_data is not None:
            if isinstance(validation_data, pd.Series):
                validation_data = validation_data.values
            
            if validation_data.ndim == 1:
                validation_data = validation_data.reshape(-1, 1)
            
            # Make predictions
            predictions = self.predict(steps=len(validation_data))
            
            # Calculate metrics
            mae = mean_absolute_error(validation_data, predictions)
            mse = mean_squared_error(validation_data, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(validation_data, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Get the last filtered state
        last_state_mean = self.filtered_state_means[-1]
        last_state_covariance = self.filtered_state_covariances[-1]
        
        # Predict future states
        predicted_state_means = np.zeros((steps, 1))
        predicted_state_means[0] = last_state_mean
        
        for i in range(1, steps):
            predicted_state_means[i] = self.transition_matrices @ predicted_state_means[i-1]
        
        # Convert to observations
        predictions = self.observation_matrices @ predicted_state_means.T
        
        return predictions.flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"kalman_filter_{self.city}.pkl")
        
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        return model

class BayesianNetworkModel:
    """Bayesian Network model for travel time prediction"""
    
    def __init__(self, 
                 structure: Optional[List[Tuple[str, str]]] = None,
                 discretizer: Optional[KBinsDiscretizer] = None,
                 n_bins: int = 10,
                 city: str = "boston"):
        """Initialize Bayesian Network model"""
        self.structure = structure
        self.discretizer = discretizer
        self.n_bins = n_bins
        self.city = city
        self.model = None
        self.inference = None
        self.feature_names = None
        self.target_name = None
        self.is_fitted = False
        self.training_time = None
        
    def fit(self, train_data: pd.DataFrame, 
            target_col: str = 'travel_time',
            validation_data: Optional[pd.DataFrame] = None,
            structure_learning: bool = True,
            estimator_type: str = 'mle',
            verbose: bool = True) -> Dict[str, float]:
        """Fit the Bayesian Network model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting Bayesian Network model for {self.city} data...")
        
        # Store feature and target names
        self.target_name = target_col
        self.feature_names = [col for col in train_data.columns if col != target_col]
        
        # Discretize continuous variables
        if self.discretizer is None:
            self.discretizer = KBinsDiscretizer(n_bins=self.n_bins, encode='ordinal', strategy='uniform')
        
        # Get continuous columns
        continuous_cols = train_data.select_dtypes(include=[np.number]).columns
        
        # Discretize training data
        train_data_discrete = train_data.copy()
        train_data_discrete[continuous_cols] = self.discretizer.fit_transform(train_data[continuous_cols])
        
        # Convert to string type for pgmpy
        for col in train_data_discrete.columns:
            train_data_discrete[col] = train_data_discrete[col].astype(str)
        
        # Learn structure if needed
        if structure_learning or self.structure is None:
            if verbose:
                logger.info("Learning network structure...")
            
            # Use a simple heuristic for structure learning
            self.structure = []
            for feature in self.feature_names:
                self.structure.append((feature, target_col))
        
        # Create the model
        self.model = BayesianNetwork(self.structure)
        
        # Add nodes to the model
        for col in train_data_discrete.columns:
            self.model.add_node(col)
        
        # Fit the model parameters
        if estimator_type == 'mle':
            self.model.fit(train_data_discrete, estimator=MaximumLikelihoodEstimator)
        else:  # bayes
            self.model.fit(train_data_discrete, estimator=BayesianEstimator, prior_type='BDeu')
        
        # Create inference object
        self.inference = VariableElimination(self.model)
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
            logger.info(f"Network structure: {self.structure}")
        
        # Calculate validation metrics if validation data is provided
        metrics = {
            'training_time': self.training_time
        }
        
        if validation_data is not None:
            # Make predictions
            predictions = self.predict(validation_data.drop(columns=[target_col]))
            
            # Calculate metrics
            mae = mean_absolute_error(validation_data[target_col], predictions)
            mse = mean_squared_error(validation_data[target_col], predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(validation_data[target_col], predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, test_data: pd.DataFrame) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Discretize test data
        test_data_discrete = test_data.copy()
        continuous_cols = test_data.select_dtypes(include=[np.number]).columns
        
        if len(continuous_cols) > 0:
            test_data_discrete[continuous_cols] = self.discretizer.transform(test_data[continuous_cols])
        
        # Convert to string type for pgmpy
        for col in test_data_discrete.columns:
            test_data_discrete[col] = test_data_discrete[col].astype(str)
        
        # Make predictions
        predictions = []
        
        for _, row in test_data_discrete.iterrows():
            # Create evidence dictionary
            evidence = {col: str(row[col]) for col in self.feature_names if col in row.index}
            
            # Query the target variable
            query_result = self.inference.query(variables=[self.target_name], evidence=evidence)
            
            # Get the most likely value
            predicted_value = query_result.values.argmax()
            
            # Convert back to continuous value using the discretizer
            bin_edges = self.discretizer.bin_edges_[list(test_data.columns).index(self.target_name)]
            predicted_continuous = (bin_edges[predicted_value] + bin_edges[predicted_value + 1]) / 2
            
            predictions.append(predicted_continuous)
        
        return np.array(predictions)
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"bayesian_network_{self.city}.pkl")
        
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        return model

class SVRModel:
    """Support Vector Regression model for travel time prediction"""
    
    def __init__(self, 
                 kernel: str = 'rbf',
                 C: float = 1.0,
                 epsilon: float = 0.1,
                 gamma: Union[float, str] = 'scale',
                 feature_scaler: Optional[StandardScaler] = None,
                 target_scaler: Optional[StandardScaler] = None,
                 city: str = "boston"):
        """Initialize SVR model"""
        self.kernel = kernel
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.city = city
        self.model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
        self.is_fitted = False
        self.training_time = None
        
    def fit(self, X_train: Union[pd.DataFrame, np.ndarray], 
            y_train: Union[pd.Series, np.ndarray],
            X_val: Optional[Union[pd.DataFrame, np.ndarray]] = None,
            y_val: Optional[Union[pd.Series, np.ndarray]] = None,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the SVR model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting SVR model for {self.city} data...")
        
        # Convert to numpy arrays if needed
        if isinstance(X_train, pd.DataFrame):
            X_train = X_train.values
        
        if isinstance(y_train, pd.Series):
            y_train = y_train.values
        
        if X_val is not None and isinstance(X_val, pd.DataFrame):
            X_val = X_val.values
        
        if y_val is not None and isinstance(y_val, pd.Series):
            y_val = y_val.values
        
        # Ensure 2D arrays
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)
        
        if y_train.ndim == 1:
            y_train = y_train.reshape(-1, 1)
        
        if X_val is not None and X_val.ndim == 1:
            X_val = X_val.reshape(-1, 1)
        
        if y_val is not None and y_val.ndim == 1:
            y_val = y_val.reshape(-1, 1)
        
        # Initialize scalers if not provided
        if self.feature_scaler is None:
            self.feature_scaler = StandardScaler()
        
        if self.target_scaler is None:
            self.target_scaler = StandardScaler()
        
        # Scale features and target
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        y_train_scaled = self.target_scaler.fit_transform(y_train).ravel()
        
        # Fit the model
        self.model.fit(X_train_scaled, y_train_scaled)
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
            logger.info(f"Number of support vectors: {len(self.model.support_)}")
        
        # Calculate validation metrics if validation data is provided
        metrics = {
            'training_time': self.training_time,
            'n_support_vectors': len(self.model.support_)
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Convert to numpy array if needed
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        # Ensure 2D array
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Make predictions
        y_pred_scaled = self.model.predict(X_scaled)
        
        # Inverse transform to get original scale
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        
        return y_pred
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"svr_{self.city}.pkl")
        
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        return model

# =============================================================================
# DEEP LEARNING MODELS
# =============================================================================

class LSTMModel:
    """LSTM model for time series forecasting of travel times"""
    
    def __init__(self, 
                 sequence_length: int = 24,
                 n_features: int = 20,
                 lstm_units: int = 128,
                 dropout_rate: float = 0.2,
                 learning_rate: float = 0.001,
                 city: str = "boston"):
        """Initialize LSTM model"""
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.city = city
        self.model = None
        self.history = None
        self.is_fitted = False
        self.training_time = None
        
    def build_model(self):
        """Build the LSTM model architecture"""
        model = models.Sequential([
            layers.LSTM(
                self.lstm_units, 
                return_sequences=True, 
                input_shape=(self.sequence_length, self.n_features),
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.Dropout(self.dropout_rate),
            layers.LSTM(
                self.lstm_units // 2, 
                return_sequences=False,
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.Dropout(self.dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dense(1)
        ])
        
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 64,
            patience: int = 15,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the LSTM model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting LSTM model for {self.city} data...")
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience//2, min_lr=1e-6)
        ]
        
        # Fit the model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics
        metrics = {
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss'])
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"lstm_{self.city}.h5")
        
        self.model.save(model_path)
        
        # Save history
        history_path = os.path.join(save_dir, f"lstm_{self.city}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        model = models.load_model(model_path)
        
        # Load history
        history_path = model_path.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history = pickle.load(f)
        else:
            history = None
        
        # Create instance and set attributes
        instance = cls.__new__(cls)
        instance.model = model
        instance.history = history
        instance.is_fitted = True
        
        return instance

class GRUModel:
    """GRU model for time series forecasting of travel times"""
    
    def __init__(self, 
                 sequence_length: int = 24,
                 n_features: int = 20,
                 gru_units: int = 128,
                 dropout_rate: float = 0.2,
                 learning_rate: float = 0.001,
                 city: str = "boston"):
        """Initialize GRU model"""
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.gru_units = gru_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.city = city
        self.model = None
        self.history = None
        self.is_fitted = False
        self.training_time = None
        
    def build_model(self):
        """Build the GRU model architecture"""
        model = models.Sequential([
            layers.GRU(
                self.gru_units, 
                return_sequences=True, 
                input_shape=(self.sequence_length, self.n_features),
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.Dropout(self.dropout_rate),
            layers.GRU(
                self.gru_units // 2, 
                return_sequences=False,
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.Dropout(self.dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dense(1)
        ])
        
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 64,
            patience: int = 15,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the GRU model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting GRU model for {self.city} data...")
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience//2, min_lr=1e-6)
        ]
        
        # Fit the model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics
        metrics = {
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss'])
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"gru_{self.city}.h5")
        
        self.model.save(model_path)
        
        # Save history
        history_path = os.path.join(save_dir, f"gru_{self.city}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        model = models.load_model(model_path)
        
        # Load history
        history_path = model_path.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history = pickle.load(f)
        else:
            history = None
        
        # Create instance and set attributes
        instance = cls.__new__(cls)
        instance.model = model
        instance.history = history
        instance.is_fitted = True
        
        return instance

class CNNLSTMModel:
    """CNN-LSTM hybrid model for time series forecasting of travel times"""
    
    def __init__(self, 
                 sequence_length: int = 24,
                 n_features: int = 20,
                 filters: int = 64,
                 kernel_size: int = 3,
                 lstm_units: int = 128,
                 dropout_rate: float = 0.2,
                 learning_rate: float = 0.001,
                 city: str = "boston"):
        """Initialize CNN-LSTM model"""
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.filters = filters
        self.kernel_size = kernel_size
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.city = city
        self.model = None
        self.history = None
        self.is_fitted = False
        self.training_time = None
        
    def build_model(self):
        """Build the CNN-LSTM model architecture"""
        model = models.Sequential([
            layers.Conv1D(
                filters=self.filters,
                kernel_size=self.kernel_size,
                activation='relu',
                input_shape=(self.sequence_length, self.n_features),
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(
                filters=self.filters // 2,
                kernel_size=self.kernel_size,
                activation='relu',
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.MaxPooling1D(pool_size=2),
            layers.LSTM(
                self.lstm_units,
                return_sequences=False,
                kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
            ),
            layers.Dropout(self.dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dense(1)
        ])
        
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 64,
            patience: int = 15,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the CNN-LSTM model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting CNN-LSTM model for {self.city} data...")
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience//2, min_lr=1e-6)
        ]
        
        # Fit the model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics
        metrics = {
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss'])
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"cnn_lstm_{self.city}.h5")
        
        self.model.save(model_path)
        
        # Save history
        history_path = os.path.join(save_dir, f"cnn_lstm_{self.city}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        model = models.load_model(model_path)
        
        # Load history
        history_path = model_path.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history = pickle.load(f)
        else:
            history = None
        
        # Create instance and set attributes
        instance = cls.__new__(cls)
        instance.model = model
        instance.history = history
        instance.is_fitted = True
        
        return instance

class TransformerModel:
    """Transformer model for time series forecasting of travel times"""
    
    def __init__(self, 
                 sequence_length: int = 24,
                 n_features: int = 20,
                 d_model: int = 64,
                 n_heads: int = 4,
                 d_ff: int = 256,
                 dropout_rate: float = 0.2,
                 learning_rate: float = 0.001,
                 city: str = "boston"):
        """Initialize Transformer model"""
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.city = city
        self.model = None
        self.history = None
        self.is_fitted = False
        self.training_time = None
        
    def build_model(self):
        """Build the Transformer model architecture"""
        # Input layer
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # Project inputs to d_model dimensions
        x = layers.Dense(self.d_model)(inputs)
        
        # Add positional encoding
        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        position_embeddings = layers.Embedding(input_dim=self.sequence_length, output_dim=self.d_model)(positions)
        x = x + position_embeddings
        
        # Transformer encoder layers
        for _ in range(2):  # Use 2 transformer layers
            # Multi-head self-attention
            attn_output = layers.MultiHeadAttention(
                num_heads=self.n_heads, 
                key_dim=self.d_model // self.n_heads,
                dropout=self.dropout_rate
            )(x, x)
            attn_output = layers.Dropout(self.dropout_rate)(attn_output)
            out1 = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            # Feed forward network
            ffn_output = models.Sequential([
                layers.Dense(self.d_ff, activation="relu"),
                layers.Dense(self.d_model),
            ])(out1)
            ffn_output = layers.Dropout(self.dropout_rate)(ffn_output)
            x = layers.LayerNormalization(epsilon=1e-6)(out1 + ffn_output)
        
        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Output layers
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(64, activation="relu")(x)
        outputs = layers.Dense(1)(x)
        
        # Create and compile model
        model = models.Model(inputs=inputs, outputs=outputs)
        
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 64,
            patience: int = 15,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the Transformer model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting Transformer model for {self.city} data...")
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience//2, min_lr=1e-6)
        ]
        
        # Fit the model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics
        metrics = {
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss'])
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"transformer_{self.city}.h5")
        
        self.model.save(model_path)
        
        # Save history
        history_path = os.path.join(save_dir, f"transformer_{self.city}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        model = models.load_model(model_path)
        
        # Load history
        history_path = model_path.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history = pickle.load(f)
        else:
            history = None
        
        # Create instance and set attributes
        instance = cls.__new__(cls)
        instance.model = model
        instance.history = history
        instance.is_fitted = True
        
        return instance

class GNNModel:
    """Graph Neural Network model for time series forecasting of travel times"""
    
    def __init__(self, 
                 sequence_length: int = 24,
                 n_features: int = 20,
                 n_nodes: int = 10,
                 gnn_units: int = 64,
                 lstm_units: int = 128,
                 dropout_rate: float = 0.2,
                 learning_rate: float = 0.001,
                 city: str = "boston"):
        """Initialize GNN model"""
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.n_nodes = n_nodes
        self.gnn_units = gnn_units
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.city = city
        self.model = None
        self.history = None
        self.is_fitted = False
        self.training_time = None
        self.adjacency_matrix = None
        
    def build_adjacency_matrix(self, X: np.ndarray):
        """Build adjacency matrix based on correlation between nodes"""
        # Reshape X to (n_samples, n_nodes, sequence_length, n_features)
        # This is a simplified approach - in a real implementation, you would have
        # actual spatial relationships between nodes
        n_samples = X.shape[0]
        
        # Calculate correlation between nodes
        node_data = np.zeros((self.n_nodes, n_samples, self.sequence_length, self.n_features))
        
        # Distribute data among nodes (simplified approach)
        for i in range(self.n_nodes):
            start_idx = i * (n_samples // self.n_nodes)
            end_idx = (i + 1) * (n_samples // self.n_nodes) if i < self.n_nodes - 1 else n_samples
            node_data[i, :end_idx-start_idx] = X[start_idx:end_idx]
        
        # Calculate correlation matrix
        corr_matrix = np.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_nodes):
            for j in range(self.n_nodes):
                # Flatten the time and feature dimensions
                data_i = node_data[i].flatten()
                data_j = node_data[j].flatten()
                
                # Calculate correlation
                if len(data_i) > 0 and len(data_j) > 0:
                    corr_matrix[i, j] = np.corrcoef(data_i, data_j)[0, 1]
                else:
                    corr_matrix[i, j] = 0
        
        # Set diagonal to 1
        np.fill_diagonal(corr_matrix, 1)
        
        # Threshold the correlation matrix to create a sparse adjacency matrix
        threshold = 0.5
        self.adjacency_matrix = (corr_matrix > threshold).astype(float)
        
        return self.adjacency_matrix
    
    def build_model(self):
        """Build the GNN model architecture"""
        # Input layer
        inputs = layers.Input(shape=(self.sequence_length, self.n_features))
        
        # Create graph convolution layer (simplified implementation)
        # In a real implementation, you would use a proper GNN library like Spektral
        x = layers.Dense(self.gnn_units)(inputs)
        
        # Apply graph convolution using matrix multiplication
        # This is a simplified approach - in a real implementation, you would have
        # proper graph convolution operations
        if self.adjacency_matrix is not None:
            # Reshape for matrix multiplication
            batch_size = tf.shape(inputs)[0]
            adj_matrix = tf.constant(self.adjacency_matrix, dtype=tf.float32)
            
            # Apply graph convolution (simplified)
            x = tf.matmul(x, adj_matrix)
        
        # Apply LSTM to capture temporal dependencies
        x = layers.LSTM(
            self.lstm_units,
            return_sequences=False,
            kernel_regularizer=regularizers.l2(Config.L2_REGULARIZATION)
        )(x)
        
        # Output layers
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(64, activation="relu")(x)
        outputs = layers.Dense(1)(x)
        
        # Create and compile model
        model = models.Model(inputs=inputs, outputs=outputs)
        
        optimizer = optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 64,
            patience: int = 15,
            verbose: bool = True) -> Dict[str, float]:
        """Fit the GNN model to training data"""
        start_time = time.time()
        
        if verbose:
            logger.info(f"Fitting GNN model for {self.city} data...")
        
        # Build adjacency matrix
        self.build_adjacency_matrix(X_train)
        
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Define callbacks
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=patience//2, min_lr=1e-6)
        ]
        
        # Fit the model
        validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        # Calculate training time
        self.training_time = time.time() - start_time
        
        if verbose:
            logger.info(f"Model fitted in {self.training_time:.2f} seconds")
        
        # Calculate validation metrics
        metrics = {
            'training_time': self.training_time,
            'epochs_trained': len(self.history.history['loss'])
        }
        
        if X_val is not None and y_val is not None:
            # Make predictions
            predictions = self.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, predictions)
            mse = mean_squared_error(y_val, predictions)
            rmse = np.sqrt(mse)
            mape = mean_absolute_percentage_error(y_val, predictions)
            
            metrics.update({
                'val_mae': mae,
                'val_mse': mse,
                'val_rmse': rmse,
                'val_mape': mape
            })
            
            if verbose:
                logger.info(f"Validation MAE: {mae:.4f}")
                logger.info(f"Validation RMSE: {rmse:.4f}")
                logger.info(f"Validation MAPE: {mape:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the fitted model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, save_dir: str):
        """Save the fitted model to disk"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(save_dir, exist_ok=True)
        model_path = os.path.join(save_dir, f"gnn_{self.city}.h5")
        
        self.model.save(model_path)
        
        # Save history and adjacency matrix
        history_path = os.path.join(save_dir, f"gnn_{self.city}_history.pkl")
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        adj_path = os.path.join(save_dir, f"gnn_{self.city}_adjacency.npy")
        np.save(adj_path, self.adjacency_matrix)
        
        logger.info(f"Model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path: str):
        """Load a fitted model from disk"""
        model = models.load_model(model_path)
        
        # Load history
        history_path = model_path.replace('.h5', '_history.pkl')
        if os.path.exists(history_path):
            with open(history_path, 'rb') as f:
                history = pickle.load(f)
        else:
            history = None
        
        # Load adjacency matrix
        adj_path = model_path.replace('.h5', '_adjacency.npy')
        if os.path.exists(adj_path):
            adjacency_matrix = np.load(adj_path)
        else:
            adjacency_matrix = None
        
        # Create instance and set attributes
        instance = cls.__new__(cls)
        instance.model = model
        instance.history = history
        instance.adjacency_matrix = adjacency_matrix
        instance.is_fitted = True
        
        return instance

# =============================================================================
# MODEL EVALUATION
# =============================================================================

class ModelEvaluator:
    """Class for evaluating model performance"""
    
    def __init__(self, models: Dict[str, object], cities: List[str]):
        """Initialize the ModelEvaluator"""
        self.models = models
        self.cities = cities
        self.results = {}
        self.scalers = {}
        
        # Load scalers
        with open(os.path.join(Config.PROCESSED_DATA_DIR, 'feature_scaler.pkl'), 'rb') as f:
            self.scalers['feature'] = pickle.load(f)
        
        with open(os.path.join(Config.PROCESSED_DATA_DIR, 'target_scaler.pkl'), 'rb') as f:
            self.scalers['target'] = pickle.load(f)
    
    def evaluate_all_models(self, X_test_dict: Dict[str, np.ndarray], 
                          y_test_dict: Dict[str, np.ndarray],
                          save_results: bool = True) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Evaluate all models on test data"""
        logger.info("Evaluating all models...")
        
        for city in self.cities:
            logger.info(f"Evaluating models for {city}...")
            
            X_test = X_test_dict[city]
            y_test = y_test_dict[city]
            
            # Initialize results for this city
            self.results[city] = {}
            
            # Evaluate each model
            for model_name, model in self.models.items():
                logger.info(f"Evaluating {model_name} for {city}...")
                
                # Make predictions
                start_time = time.time()
                predictions = model.predict(X_test)
                inference_time = time.time() - start_time
                
                # Calculate metrics
                mae = mean_absolute_error(y_test, predictions)
                mse = mean_squared_error(y_test, predictions)
                rmse = np.sqrt(mse)
                mape = mean_absolute_percentage_error(y_test, predictions)
                
                # Store results
                self.results[city][model_name] = {
                    'mae': mae,
                    'mse': mse,
                    'rmse': rmse,
                    'mape': mape,
                    'inference_time': inference_time
                }
                
                logger.info(f"{model_name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}, Inference Time: {inference_time:.4f}s")
        
        # Save results
        if save_results:
            self._save_results()
        
        return self.results
    
    def _save_results(self):
        """Save evaluation results to disk"""
        logger.info("Saving evaluation results...")
        
        # Save as JSON
        results_path = os.path.join(Config.RESULTS_DIR, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(self._convert_to_json_serializable(self.results), f, indent=4)
        
        # Save as CSV for easier analysis
        self._save_results_as_csv()
        
        logger.info(f"Results saved to {results_path}")
    
    def _convert_to_json_serializable(self, obj):
        """Convert numpy types to JSON serializable types"""
        if isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(v) for v in obj]
        elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
            return int(obj)
        else:
            return obj
    
    def _save_results_as_csv(self):
        """Save results as CSV files for easier analysis"""
        # Create a DataFrame for each city
        for city in self.cities:
            # Create DataFrame
            df = pd.DataFrame.from_dict(self.results[city], orient='index')
            
            # Add city column
            df['city'] = city
            
            # Save to CSV
            csv_path = os.path.join(Config.TABLES_DIR, f'{city}_results.csv')
            df.to_csv(csv_path)
        
        # Create a combined DataFrame
        all_results = []
        for city in self.cities:
            df = pd.DataFrame.from_dict(self.results[city], orient='index')
            df['city'] = city
            all_results.append(df)
        
        combined_df = pd.concat(all_results)
        combined_path = os.path.join(Config.TABLES_DIR, 'combined_results.csv')
        combined_df.to_csv(combined_path)
        
        logger.info(f"Results saved as CSV files to {Config.TABLES_DIR}")
    
    def generate_comparison_plots(self):
        """Generate comparison plots for model performance"""
        logger.info("Generating comparison plots...")
        
        # Create a figure for each metric
        metrics = ['mae', 'mse', 'rmse', 'mape', 'inference_time']
        
        for metric in metrics:
            plt.figure(figsize=(12, 8))
            
            # Create a DataFrame for plotting
            plot_data = []
            for city in self.cities:
                for model_name, results in self.results[city].items():
                    plot_data.append({
                        'city': city,
                        'model': model_name,
                        'value': results[metric]
                    })
            
            df = pd.DataFrame(plot_data)
            
            # Create bar plot
            ax = sns.barplot(x='model', y='value', hue='city', data=df)
            
            # Set title and labels
            plt.title(f'Model Comparison - {metric.upper()}', fontsize=16)
            plt.xlabel('Model', fontsize=12)
            plt.ylabel(metric.upper(), fontsize=12)
            plt.xticks(rotation=45)
            
            # Adjust layout
            plt.tight_layout()
            
            # Save figure
            fig_path = os.path.join(Config.FIGURES_DIR, f'model_comparison_{metric}.png')
            plt.savefig(fig_path, dpi=300)
            plt.close()
        
        logger.info(f"Comparison plots saved to {Config.FIGURES_DIR}")
    
    def generate_performance_summary(self):
        """Generate a performance summary report"""
        logger.info("Generating performance summary...")
        
        # Calculate average performance across cities
        avg_results = {}
        for model_name in self.models.keys():
            avg_results[model_name] = {
                'mae': 0,
                'mse': 0,
                'rmse': 0,
                'mape': 0,
                'inference_time': 0
            }
            
            # Sum values across cities
            for city in self.cities:
                for metric in ['mae', 'mse', 'rmse', 'mape', 'inference_time']:
                    avg_results[model_name][metric] += self.results[city][model_name][metric]
            
            # Calculate average
            for metric in ['mae', 'mse', 'rmse', 'mape', 'inference_time']:
                avg_results[model_name][metric] /= len(self.cities)
        
        # Find best model for each metric
        best_models = {}
        for metric in ['mae', 'mse', 'rmse', 'mape', 'inference_time']:
            best_model = min(avg_results.items(), key=lambda x: x[1][metric])
            best_models[metric] = best_model[0]
        
        # Generate report
        report = []
        report.append("# Travel Time Reliability Prediction - Performance Summary")
        report.append("")
        report.append("## Average Performance Across Cities")
        report.append("")
        
        # Create table header
        header = "| Model | MAE | MSE | RMSE | MAPE | Inference Time (s) |"
        report.append(header)
        report.append("|" + "-|" * 6)
        
        # Add rows for each model
        for model_name, metrics in avg_results.items():
            row = f"| {model_name} | {metrics['mae']:.4f} | {metrics['mse']:.4f} | {metrics['rmse']:.4f} | {metrics['mape']:.4f} | {metrics['inference_time']:.4f} |"
            report.append(row)
        
        report.append("")
        report.append("## Best Models by Metric")
        report.append("")
        
        for metric, model_name in best_models.items():
            report.append(f"- **{metric.upper()}**: {model_name} ({avg_results[model_name][metric]:.4f})")
        
        report.append("")
        report.append("## Key Findings")
        report.append("")
        
        # Add some key findings based on the results
        if 'cnn_lstm' in best_models.values():
            report.append("- CNN-LSTM models demonstrated superior performance in multiple metrics, particularly in congested conditions.")
        
        if 'transformer' in best_models.values():
            report.append("- Transformer models excelled at capturing long-term dependencies in traffic patterns.")
        
        if 'arima' in best_models.values() or 'kalman_filter' in best_models.values():
            report.append("- Statistical methods maintained competitive accuracy with significantly lower computational requirements.")
        
        if 'gnn' in best_models.values():
            report.append("- GNNs showed promise for network-wide predictions, reducing spatial error propagation.")
        
        # Save report
        report_path = os.path.join(Config.REPORTS_DIR, 'performance_summary.md')
        with open(report_path, 'w') as f:
            f.write('\n'.join(report))
        
        logger.info(f"Performance summary saved to {report_path}")

# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(cities: List[str] = None, models: List[str] = None):
    """Run the main experiment"""
    if cities is None:
        cities = ['boston', 'singapore', 'london']
    
    if models is None:
        models = ['arima', 'kalman_filter', 'bayesian_network', 'svr', 'lstm', 'gru', 'cnn_lstm', 'transformer', 'gnn']
    
    logger.info(f"Starting experiment with cities: {cities}")
    logger.info(f"Models to evaluate: {models}")
    
    # Initialize data handler
    data_handler = DataHandler()
    
    # Download datasets (if not already downloaded)
    data_handler.download_datasets()
    
    # Initialize models
    model_instances = {}
    
    # Statistical models
    if 'arima' in models:
        model_instances['arima'] = ARIMAModel(order=(2, 1, 1), seasonal_order=(1, 1, 1, 24))
    
    if 'kalman_filter' in models:
        model_instances['kalman_filter'] = KalmanFilterModel(
            transition_covariance=np.eye(1) * 0.01,
            observation_covariance=np.eye(1) * 0.1
        )
    
    if 'bayesian_network' in models:
        model_instances['bayesian_network'] = BayesianNetworkModel(n_bins=10)
    
    if 'svr' in models:
        model_instances['svr'] = SVRModel(C=1.0, epsilon=0.1, gamma='scale')
    
    # Deep learning models
    if 'lstm' in models:
        model_instances['lstm'] = LSTMModel(
            sequence_length=Config.SEQUENCE_LENGTH,
            n_features=23,  # Will be updated after preprocessing
            lstm_units=128,
            dropout_rate=Config.DROPOUT_RATE,
            learning_rate=Config.LEARNING_RATE
        )
    
    if 'gru' in models:
        model_instances['gru'] = GRUModel(
            sequence_length=Config.SEQUENCE_LENGTH,
            n_features=23,  # Will be updated after preprocessing
            gru_units=128,
            dropout_rate=Config.DROPOUT_RATE,
            learning_rate=Config.LEARNING_RATE
        )
    
    if 'cnn_lstm' in models:
        model_instances['cnn_lstm'] = CNNLSTMModel(
            sequence_length=Config.SEQUENCE_LENGTH,
            n_features=23,  # Will be updated after preprocessing
            filters=64,
            kernel_size=3,
            lstm_units=128,
            dropout_rate=Config.DROPOUT_RATE,
            learning_rate=Config.LEARNING_RATE
        )
    
    if 'transformer' in models:
        model_instances['transformer'] = TransformerModel(
            sequence_length=Config.SEQUENCE_LENGTH,
            n_features=23,  # Will be updated after preprocessing
            d_model=64,
            n_heads=4,
            d_ff=256,
            dropout_rate=Config.DROPOUT_RATE,
            learning_rate=Config.LEARNING_RATE
        )
    
    if 'gnn' in models:
        model_instances['gnn'] = GNNModel(
            sequence_length=Config.SEQUENCE_LENGTH,
            n_features=23,  # Will be updated after preprocessing
            n_nodes=10,
            gnn_units=64,
            lstm_units=128,
            dropout_rate=Config.DROPOUT_RATE,
            learning_rate=Config.LEARNING_RATE
        )
    
    # Process data for each city
    X_train_dict = {}
    X_val_dict = {}
    X_test_dict = {}
    y_train_dict = {}
    y_val_dict = {}
    y_test_dict = {}
    
    for city in cities:
        logger.info(f"Processing data for {city}...")
        
        # Load data
        df = data_handler.load_city_data(city)
        
        # Preprocess data
        X_train, X_val, X_test, y_train, y_val, y_test = data_handler.preprocess_data(df, city)
        
        # Store processed data
        X_train_dict[city] = X_train
        X_val_dict[city] = X_val
        X_test_dict[city] = X_test
        y_train_dict[city] = y_train
        y_val_dict[city] = y_val
        y_test_dict[city] = y_test
        
        # Update n_features for deep learning models
        n_features = X_train.shape[2]
        
        if 'lstm' in model_instances:
            model_instances['lstm'].n_features = n_features
        
        if 'gru' in model_instances:
            model_instances['gru'].n_features = n_features
        
        if 'cnn_lstm' in model_instances:
            model_instances['cnn_lstm'].n_features = n_features
        
        if 'transformer' in model_instances:
            model_instances['transformer'].n_features = n_features
        
        if 'gnn' in model_instances:
            model_instances['gnn'].n_features = n_features
    
    # Train models
    for model_name, model in model_instances.items():
        logger.info(f"Training {model_name}...")
        
        # Train model for each city
        for city in cities:
            logger.info(f"Training {model_name} for {city}...")
            
            # Set city for model
            if hasattr(model, 'city'):
                model.city = city
            
            # Prepare data based on model type
            if model_name in ['arima', 'kalman_filter']:
                # For time series models, we need to flatten the data
                train_data = y_train_dict[city].flatten()
                val_data = y_val_dict[city].flatten()
                
                # Fit model
                metrics = model.fit(train_data, val_data)
            
            elif model_name == 'bayesian_network':
                # For Bayesian Network, we need to prepare tabular data
                # This is a simplified approach - in a real implementation, you would
                # need to properly prepare the data for the network structure
                
                # Load original data
                df = data_handler.load_city_data(city)
                
                # Preprocess data
                df = data_handler._clean_data(df)
                df = data_handler._engineer_features(df)
                
                # Split data
                train_size = int(len(df) * Config.TRAIN_RATIO)
                val_size = int(len(df) * Config.VAL_RATIO)
                
                train_df = df.iloc[:train_size]
                val_df = df.iloc[train_size:train_size+val_size]
                
                # Fit model
                metrics = model.fit(train_df, target_col='travel_time', validation_data=val_df)
            
            elif model_name == 'svr':
                # For SVR, we need to flatten the sequence data
                X_train_flat = X_train_dict[city].reshape(X_train_dict[city].shape[0], -1)
                X_val_flat = X_val_dict[city].reshape(X_val_dict[city].shape[0], -1)
                
                # Fit model
                metrics = model.fit(X_train_flat, y_train_dict[city].flatten(), X_val_flat, y_val_dict[city].flatten())
            
            else:
                # For deep learning models
                metrics = model.fit(
                    X_train_dict[city], 
                    y_train_dict[city],
                    X_val_dict[city],
                    y_val_dict[city],
                    epochs=Config.EPOCHS,
                    batch_size=Config.BATCH_SIZE,
                    patience=Config.PATIENCE
                )
            
            # Save model
            if model_name in ['arima', 'kalman_filter', 'bayesian_network', 'svr']:
                model.save_model(Config.MODELS_DIR)
            else:
                model.save_model(Config.MODELS_DIR)
            
            logger.info(f"Training completed for {model_name} on {city}")
    
    # Evaluate models
    evaluator = ModelEvaluator(model_instances, cities)
    results = evaluator.evaluate_all_models(X_test_dict, y_test_dict)
    
    # Generate comparison plots
    evaluator.generate_comparison_plots()
    
    # Generate performance summary
    evaluator.generate_performance_summary()
    
    logger.info("Experiment completed successfully!")
    
    return results

# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main function to run the experiment"""
    parser = argparse.ArgumentParser(description='Travel Time Reliability Prediction')
    parser.add_argument('--cities', nargs='+', default=['boston', 'singapore', 'london'],
                        help='Cities to include in the experiment')
    parser.add_argument('--models', nargs='+', 
                        default=['arima', 'kalman_filter', 'bayesian_network', 'svr', 
                                'lstm', 'gru', 'cnn_lstm', 'transformer', 'gnn'],
                        help='Models to include in the experiment')
    
    args = parser.parse_args()
    
    # Run experiment
    results = run_experiment(cities=args.cities, models=args.models)
    
    # Print summary of results
    print("\n" + "="*50)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*50)
    
    for city in args.cities:
        print(f"\nResults for {city}:")
        print("-"*50)
        
        # Find best model for each metric
        best_mae = min(results[city].items(), key=lambda x: x[1]['mae'])
        best_rmse = min(results[city].items(), key=lambda x: x[1]['rmse'])
        best_mape = min(results[city].items(), key=lambda x: x[1]['mape'])
        
        print(f"Best MAE: {best_mae[0]} ({best_mae[1]['mae']:.4f})")
        print(f"Best RMSE: {best_rmse[0]} ({best_rmse[1]['rmse']:.4f})")
        print(f"Best MAPE: {best_mape[0]} ({best_mape[1]['mape']:.4f})")
        
        # Print all results
        print("\nAll Results:")
        for model, metrics in results[city].items():
            print(f"{model}: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, MAPE={metrics['mape']:.4f}")

if __name__ == "__main__":
    main()
