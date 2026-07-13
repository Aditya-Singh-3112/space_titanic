from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from constants import CLEANED_TRAIN_PATH, CLEANED_TEST_PATH, TARGET_COLUMN
from exceptions import ColumnNotFoundError

train_df = pd.read_csv(CLEANED_TRAIN_PATH)
test_df = pd.read_csv(CLEANED_TEST_PATH)


class DataAnalysis:
    def __init__(self, train_df, test_df):
        self.train_df = train_df
        self.test_df = test_df

    def findRelationships(self, feature_column):
        if feature_column not in self.train_df.columns:
            raise ColumnNotFoundError(
                f"Column '{feature_column}' not found in training data."
            )

        plt.figure(figsize=(6, 4))
        sns.scatterplot(data=self.train_df, x=feature_column, y=TARGET_COLUMN)
        plt.title(f"{feature_column} vs {TARGET_COLUMN}")
        plt.tight_layout()
        plt.savefig(Path("plots") / f"{feature_column}_relationship.png")
        plt.close()

    def plotDistribution(self, feature_column):
        if feature_column not in self.train_df.columns:
            raise ColumnNotFoundError(
                f"Column '{feature_column}' not found in training data."
            )

        plt.figure(figsize=(6, 4))
        sns.histplot(data=self.train_df, x=feature_column, kde=True)
        plt.title(f"Distribution of {feature_column}")
        plt.tight_layout()
        plt.savefig(Path("plots") / f"{feature_column}_distribution.png")
        plt.close()

    def plotCorrelationMatrix(self):
        plt.figure(figsize=(10, 8))
        numeric_df = self.train_df.select_dtypes(include=["number", "bool"]).copy()

        if numeric_df.empty or numeric_df.shape[1] < 2:
            print("No numeric columns available for correlation analysis.")
            plt.close()
            return

        correlation_matrix = numeric_df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Correlation Matrix")
        plt.tight_layout()
        plt.savefig(Path("plots") / "correlation_matrix.png")
        plt.close()
    
    def plotBoxPlot(self, feature_column):
        if feature_column not in self.train_df.columns:
            raise ColumnNotFoundError(
                f"Column '{feature_column}' not found in training data."
            )

        plt.figure(figsize=(6, 4))
        sns.boxplot(data=self.train_df, x=feature_column)
        plt.title(f"Box Plot of {feature_column}")
        plt.tight_layout()
        plt.savefig(Path("plots") / f"{feature_column}_boxplot.png")
        plt.close()
    
    def checkMissingValues(self):
        missing_values_train = self.train_df.isnull().sum()
        missing_values_test = self.test_df.isnull().sum()
        return missing_values_train, missing_values_test


if __name__ == "__main__":
    Path("plots").mkdir(exist_ok=True)
    analysis = DataAnalysis(train_df, test_df)
    for column in train_df.columns:
        if column != TARGET_COLUMN:
            analysis.findRelationships(column)
            analysis.plotDistribution(column)
    analysis.plotCorrelationMatrix()
    analysis.plotBoxPlot(TARGET_COLUMN)
    missing_train, missing_test = analysis.checkMissingValues()
    print("Missing values in training data:")
    print(missing_train)
    print("Missing values in test data:")
    print(missing_test)
    print("Plots saved to the 'plots' folder.")