from utils import Utils
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

class PairPlot:
    def __init__(self, filepath: str):
        self.df = pd.read_csv(filepath)
        self._rename_columns()
        self.diagnoses = ['M', 'B']
        self.output_dir = "pair_plots"
        Utils.create_output_directory(self.output_dir)
        self.plot_colors = {
            'M': 'red',
            'B': 'blue'
        }
    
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
    
    def create_pair_plot(self):
        all_features = Utils.get_numeric_features(self.df)
        features = [f for f in all_features if f not in ['id', 'diagnosis']]
        
        print(f"Creating complete pair plot with {len(features)} features...")
        self._create_complete_pair_plot(features)
        
        print(f"Creating partial pair plots...")
        self._create_partial_pair_plots(features)
        
        print("All pair plots created successfully!")
    
    def _create_complete_pair_plot(self, features):
        n_features = len(features)
        
        fig, axes = plt.subplots(n_features, n_features, figsize=(50, 50))
        fig.suptitle('Complete Pair Plot - All Breast Cancer Features (M=Malignant, B=Benign)', 
                     fontsize=24, fontweight='bold')
        
        for i in range(n_features):
            for j in range(n_features):
                ax = axes[i, j]
                
                if i == j:
                    self._create_diagonal_histogram(ax, features[i])
                else:
                    self._create_scatter(ax, features[j], features[i])
                
                if i == n_features - 1:
                    ax.set_xlabel(features[j], fontsize=8)
                else:
                    ax.set_xticklabels([])
                
                if j == 0:
                    ax.set_ylabel(features[i], fontsize=8)
                else:
                    ax.set_yticklabels([])
                
                ax.tick_params(labelsize=6)
            
            if i % 5 == 0:
                print(f"Progress: {i+1}/{n_features} rows completed")
        
        handles = [plt.Line2D([0], [0], marker='o', color='w', 
                             markerfacecolor=self.plot_colors[diagnosis], 
                             markersize=10, 
                             label=f'{diagnosis} ({"Malignant" if diagnosis == "M" else "Benign"})') 
                  for diagnosis in self.diagnoses]
        fig.legend(handles=handles, loc='upper right', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/pair_plot_complete.png", dpi=150)
        plt.close()
        
        print(f"Complete pair plot saved to {self.output_dir}/pair_plot_complete.png")
    
    def _create_partial_pair_plots(self, features):
        n_features = len(features)
        features_per_plot = 10
        
        for start_idx in range(0, n_features, features_per_plot):
            end_idx = min(start_idx + features_per_plot, n_features)
            subset_features = features[start_idx:end_idx]
            n_subset = len(subset_features)
            
            fig, axes = plt.subplots(n_subset, n_subset, figsize=(20, 20))
            fig.suptitle(f'Pair Plot - Features {start_idx+1} to {end_idx} (M=Malignant, B=Benign)', 
                         fontsize=16, fontweight='bold')
            
            if n_subset == 1:
                axes = np.array([[axes]])
            elif n_subset > 1 and axes.ndim == 1:
                axes = axes.reshape(n_subset, 1)
            
            for i in range(n_subset):
                for j in range(n_subset):
                    ax = axes[i, j]
                    
                    if i == j:
                        self._create_diagonal_histogram(ax, subset_features[i])
                    else:
                        self._create_scatter(ax, subset_features[j], subset_features[i])
                    
                    if i == n_subset - 1:
                        ax.set_xlabel(subset_features[j], fontsize=10)
                    else:
                        ax.set_xticklabels([])
                    
                    if j == 0:
                        ax.set_ylabel(subset_features[i], fontsize=10)
                    else:
                        ax.set_yticklabels([])
                    
                    ax.tick_params(labelsize=8)
            
            handles = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=self.plot_colors[diagnosis], 
                                 markersize=10, 
                                 label=f'{diagnosis} ({"Malignant" if diagnosis == "M" else "Benign"})') 
                      for diagnosis in self.diagnoses]
            fig.legend(handles=handles, loc='upper right', fontsize=12)
            
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/pair_plot_part_{start_idx+1}_to_{end_idx}.png", dpi=150)
            plt.close()
            
            print(f"Partial pair plot saved: features {start_idx+1} to {end_idx}")
    
    def _create_diagonal_histogram(self, ax, feature: str):
        common_data = self.df[self.df[feature].notna()]
        
        if len(common_data) == 0:
            return
        
        all_values = common_data[feature].tolist()
        if not all_values:
            return
        
        min_val = Utils.get_min(all_values)
        max_val = Utils.get_max(all_values)
        n_bins = 20
        bin_width = (max_val - min_val) / n_bins
        bins = [min_val + i * bin_width for i in range(n_bins + 1)]
        
        for diagnosis in self.diagnoses:
            diagnosis_data = common_data[common_data['diagnosis'] == diagnosis]
            
            if len(diagnosis_data) > 0:
                values = diagnosis_data[feature].tolist()
                ax.hist(values, bins=bins, alpha=0.6, 
                       color=self.plot_colors[diagnosis], 
                       edgecolor='black', linewidth=0.3)
        
        ax.grid(True, alpha=0.3)
    
    def _create_scatter(self, ax, feature_x: str, feature_y: str):
        common_data = self._get_common_data(feature_x, feature_y)
        
        if len(common_data) == 0:
            return
        
        for diagnosis in self.diagnoses:
            diagnosis_data = common_data[common_data['diagnosis'] == diagnosis]
            
            if len(diagnosis_data) > 0:
                x = diagnosis_data[feature_x]
                y = diagnosis_data[feature_y]
                
                ax.scatter(x, y, c=self.plot_colors[diagnosis], 
                          alpha=0.6, edgecolor='black', 
                          linewidth=0.3, s=15)
        
        ax.grid(True, alpha=0.3)
    
    def _get_common_data(self, feature1: str, feature2: str):
        mask = self.df[feature1].notna() & self.df[feature2].notna()
        return self.df[mask]

def main():
    pair_plot = PairPlot("datasets/data.csv")
    pair_plot.create_pair_plot()

if __name__ == "__main__":
    main()