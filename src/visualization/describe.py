from utils import Utils
import pandas as pd
import numpy as np
import os
from typing import List, Dict, Any

class Describe():
    
    def __init__(self, filepath: str) -> None:
        self.df = pd.read_csv(filepath)
        self._rename_columns()
        
    def _rename_columns(self) -> None:
        new_columns = []
        for i, col in enumerate(self.df.columns):
            if i == 0:
                new_columns.append('id')
            elif i == 1:
                new_columns.append('diagnosis')
            else:
                new_columns.append(f'feat{i-1}')
        self.df.columns = new_columns
        
    def _truncate_name(self, name: str, max_len: int = 10) -> str:
        if len(name) <= max_len:
            return name
        return name[:max_len-3] + "..."

    def _calculate_optimal_column_width(self, feature_count: int) -> int:
        terminal_width = os.get_terminal_size().columns
        label_width = 12
        available_width = terminal_width - label_width - 2
        
        if feature_count == 0:
            return 15
        
        optimal_width = available_width // feature_count
        return max(10, min(optimal_width, 15))

    def print_data(self) -> None:
        all_features = Utils.get_numeric_features(self.df)
        numeric_features = [f for f in all_features if f not in ['id', 'diagnosis']]
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Number of features: {len(numeric_features)}")
        print(f"Diagnosis distribution:")
        print(self.df['diagnosis'].value_counts())
        print("\n")
        
        features_per_page = self._calculate_features_per_page()
        
        for page_start in range(0, len(numeric_features), features_per_page):
            page_end = min(page_start + features_per_page, len(numeric_features))
            page_features = numeric_features[page_start:page_end]
            
            self._print_page(page_features, page_start, len(numeric_features))
            
            if page_end < len(numeric_features):
                print("\n" + "="*80 + "\n")
    
    def _calculate_features_per_page(self) -> int:
        terminal_width = os.get_terminal_size().columns
        label_width = 12
        col_width = 11
        available_width = terminal_width - label_width - 2
        
        return max(1, available_width // col_width)
    
    def _print_page(self, features: List[str], start_idx: int, total: int) -> None:
        col_width = 11
        
        if start_idx > 0:
            print(f"Features {start_idx + 1} to {start_idx + len(features)} of {total}")
        else:
            print(f"Features 1 to {len(features)} of {total}")
        
        print(f"{'':>12}", end="")
        for feature in features:
            truncated = self._truncate_name(feature, col_width-1)
            print(f"{truncated:>{col_width}}", end="")
        print()

        stats_names = ['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max', 
                       'Range', 'IQR', 'Skewness', 'Kurtosis', 'Outliers']
        
        for stat_name in stats_names:
            print(f"{stat_name:>12}", end="")
            for feature in features:
                stats = self._calculate_stats(feature)
                value = stats[stat_name]
                formatted_value = self._format_value(value, col_width)
                print(f"{formatted_value:>{col_width}}", end="")
            print()

    def _format_value(self, value: float, col_width: int) -> str:
        if np.isnan(value):
            return "NaN"
        
        if abs(value) >= 1e6:
            return f"{value:.1e}"
        elif abs(value) >= 1000:
            return f"{value:.0f}"
        elif abs(value) >= 10:
            return f"{value:.2f}"
        elif abs(value) >= 1:
            return f"{value:.3f}"
        else:
            return f"{value:.4f}"

    def _calculate_stats(self, feature_name: str) -> Dict[str, float]:
        return {
            'Count': self._get_count(feature_name),
            'Mean': self._get_mean(feature_name),
            'Std': self._get_std(feature_name),
            'Min': Utils.get_min(self.df[feature_name].dropna()),
            '25%': self._get_percentile(feature_name, 25),
            '50%': self._get_percentile(feature_name, 50),
            '75%': self._get_percentile(feature_name, 75),
            'Max': Utils.get_max(self.df[feature_name].dropna()),
            'Range': self._get_range(feature_name),
            'IQR': self._get_iqr(feature_name),
            'Skewness': self._get_skewness(feature_name),
            'Kurtosis': self._get_kurtosis(feature_name),
            'Outliers': self._get_outliers_count(feature_name)
        }

    def _get_count(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        return float(len(column_data))

    def _get_mean(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) == 0:
            return float('nan')
        return sum(column_data) / len(column_data)
    
    def _get_std(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) <= 1:
            return float('nan')
        
        mean = self._get_mean(feature_name)
        variance = sum((x - mean) ** 2 for x in column_data) / (len(column_data) - 1)
        return variance ** 0.5
    
    def _get_percentile(self, feature_name: str, percentile: float) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) == 0:
            return float('nan')
        
        sorted_values = sorted(column_data)
        n = len(sorted_values)
        
        index = (percentile / 100.0) * (n - 1)
        
        if index.is_integer():
            return float(sorted_values[int(index)])
        else:
            lower_index = int(index)
            upper_index = lower_index + 1
            
            if upper_index >= n:
                return float(sorted_values[-1])
            
            lower_value = sorted_values[lower_index]
            upper_value = sorted_values[upper_index]
            
            weight = index - lower_index
            return float(lower_value + weight * (upper_value - lower_value))

    def _get_variance(self, feature_name: str) -> float:
        std = self._get_std(feature_name)
        if pd.isna(std):
            return float('nan')
        return std ** 2

    def _get_range(self, feature_name: str) -> float:
        max_val = Utils.get_max(self.df[feature_name].dropna())
        min_val = Utils.get_min(self.df[feature_name].dropna())
        if pd.isna(max_val) or pd.isna(min_val):
            return float('nan')
        return max_val - min_val

    def _get_iqr(self, feature_name: str) -> float:
        q75 = self._get_percentile(feature_name, 75)
        q25 = self._get_percentile(feature_name, 25)
        if pd.isna(q75) or pd.isna(q25):
            return float('nan')
        return q75 - q25

    def _get_skewness(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) < 3:
            return float('nan')
        
        mean = self._get_mean(feature_name)
        std = self._get_std(feature_name)
        if std == 0 or pd.isna(std):
            return float('nan')
        
        n = len(column_data)
        skew = sum(((x - mean) / std) ** 3 for x in column_data) / n
        return skew

    def _get_kurtosis(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) < 4:
            return float('nan')
        
        mean = self._get_mean(feature_name)
        std = self._get_std(feature_name)
        if std == 0 or pd.isna(std):
            return float('nan')
        
        n = len(column_data)
        kurt = sum(((x - mean) / std) ** 4 for x in column_data) / n - 3
        return kurt

    def _get_median_absolute_deviation(self, feature_name: str) -> float:
        column_data = self.df[feature_name].dropna()
        if len(column_data) == 0:
            return float('nan')
        
        median = self._get_percentile(feature_name, 50)
        deviations = [abs(x - median) for x in column_data]
        sorted_deviations = sorted(deviations)
        n = len(sorted_deviations)
        
        if n % 2 == 0:
            return (sorted_deviations[n//2 - 1] + sorted_deviations[n//2]) / 2
        else:
            return sorted_deviations[n//2]

    def _get_outliers_count(self, feature_name: str) -> float:
        q25 = self._get_percentile(feature_name, 25)
        q75 = self._get_percentile(feature_name, 75)
        iqr = self._get_iqr(feature_name)
        
        if pd.isna(q25) or pd.isna(q75) or pd.isna(iqr):
            return float('nan')
        
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        
        column_data = self.df[feature_name].dropna()
        outliers = [x for x in column_data if x < lower_bound or x > upper_bound]
        return float(len(outliers))

def main() -> None:
    describe = Describe("datasets/data.csv")
    describe.print_data()

if __name__ == "__main__":
    main()