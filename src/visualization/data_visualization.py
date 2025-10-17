import pandas as pd
import numpy as np
from describe import Describe
from pair_plot import PairPlot
        
def main():
    datasets_path = "datasets/data.csv"
    describe = Describe(datasets_path)
    pair_plot = PairPlot(datasets_path)
    
    describe.print_data()
    pair_plot.create_pair_plot()

if __name__ == "__main__":
    main()