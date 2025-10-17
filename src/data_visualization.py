import pandas as pd

class DataVisualization:
    def __init__(self, datasets_path : str):
        self.data = pd.read_csv(datasets_path)
        
def main():
    datasets_path = "datasets/data.csv"
    viz = DataVisualization(datasets_path)