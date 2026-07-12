import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from constants.py import TRAIN_PATH, TEST_PATH, TARGET_COLUMN
import exceptions as e

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

class DataAnalysis:
    def __init__(self, train_df, test_df):
        self.train_df = train_df
        self.test_df = test_df
    
    def findRelationships(self, feature_column):
        if feature_column not in self.train_df.columns:
            raise e.ColumnNotFoundError(f"Column '{feature_column}' not found in training data.")
        
        sns.scatterplot(data=self.train_df, x=feature_column, y=TARGET_COLUMN)
        plt.show()
    
    def plotDistribution(self, feature_column):
        if feature_column not in self.train_df.columns:
            raise e.ColumnNotFoundError(f"Column '{feature_column}' not found in training data.")
        
        sns.histplot(data=self.train_df, x=feature_column, kde=True)
        plt.show()
    
    