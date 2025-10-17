import pandas as pd
import numpy as np
from prepare_data import PrepareData

class Train:
    def __init__(self, dataset_path: str):
        self.prepared_data = PrepareData(dataset_path).prepare_data()

    def train_model(self):
        # Implement training logic here
        pass

def main():
    dataset_path = "datasets/data.csv"
    train = Train(dataset_path)

if __name__ == "__main__":
    main()