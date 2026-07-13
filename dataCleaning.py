import pandas as pd
import numpy as np
from constants import TRAIN_PATH, TEST_PATH, FEATURE_COLUMNS
import sklearn.preprocessing as preprocessing

class DataCleaning:
    def __init__(self, train_path=TRAIN_PATH, test_path=TEST_PATH):
        self.train_df = pd.read_csv(train_path)
        self.test_df = pd.read_csv(test_path)

    def fill_missing_values(self):
        for column in FEATURE_COLUMNS:
            if column in self.train_df.columns:
                median_value = self.train_df[column].median()
                self.train_df[column] = self.train_df[column].fillna(median_value)
            if column in self.test_df.columns:
                median_value = self.test_df[column].median()
                self.test_df[column] = self.test_df[column].fillna(median_value)

    def encode_categorical_features(self):
        categorical_columns = self.train_df.select_dtypes(include=['object']).columns
        for column in categorical_columns:
            if column in self.train_df.columns:
                le = preprocessing.LabelEncoder()
                self.train_df[column] = le.fit_transform(self.train_df[column])
            if column in self.test_df.columns:
                le = preprocessing.LabelEncoder()
                self.test_df[column] = le.fit_transform(self.test_df[column])

    def get_cleaned_data(self):
        return self.train_df, self.test_df

if __name__ == "__main__":
    data_cleaning = DataCleaning()
    data_cleaning.fill_missing_values()
    data_cleaning.encode_categorical_features()
    train_df, test_df = data_cleaning.get_cleaned_data()
    train_df.to_csv("data/cleaned_train.csv", index=False)
    test_df.to_csv("data/cleaned_test.csv", index=False)
    print("Cleaned data saved to 'data/cleaned_train.csv' and 'data/cleaned_test.csv'.")