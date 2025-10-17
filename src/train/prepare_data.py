import pandas as pd
import numpy as np
import json

class PrepareData:
    def __init__(self, filepath: str) -> None:
        self.df = self._load_data(filepath)
        self.normalization_params = {}
        self.standardize_features()
        # self.save_normalization_params()
    
    def _load_data(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath, header=None)
        
        new_columns = ['Index', 'Label']
        num_features = len(df.columns) - 2
        new_columns.extend([f'feature_{i+1}' for i in range(num_features)])
        
        df.columns = new_columns
        return df
    
    def standardize_features(self) -> None:
        feature_cols = [col for col in self.df.columns if col.startswith('feature_')]
        
        for col in feature_cols:
            mean_val = self.df[col].mean()
            std_val = self.df[col].std()
            
            self.normalization_params[col] = {
                'mean': mean_val,
                'std': std_val
            }
            
            self.df[col] = (self.df[col] - mean_val) / std_val
    
    def save_normalization_params(self, filepath: str = "normalization_params.json") -> None:
        with open(filepath, 'w') as f:
            json.dump(self.normalization_params, f, indent=4)
        print(f"Normalization parameters saved to {filepath}")
    
    def prepare_data(self) -> pd.DataFrame:
        print(f"Dataset loaded: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        print(f"\nFirst rows:")
        print(self.df.head())
        return self.df
    
    @staticmethod
    def load_normalization_params(filepath: str = "normalization_params.json") -> dict:
        with open(filepath, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def normalize_new_data(data: np.ndarray, params: dict) -> np.ndarray:
        normalized_data = data.copy()
        
        for i, col in enumerate(sorted([k for k in params.keys() if k.startswith('feature_')])):
            mean_val = params[col]['mean']
            std_val = params[col]['std']
            normalized_data[:, i] = (normalized_data[:, i] - mean_val) / std_val
        
        return normalized_data