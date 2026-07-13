from train import Train, Evaluate
from constants import FEATURE_COLUMNS, TARGET_COLUMN, EPOCHS, BATCH_SIZE, CLEANED_TRAIN_PATH, CLEANED_TEST_PATH
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data():
    data = pd.read_csv(CLEANED_TRAIN_PATH)
    
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, y_train, X_test, y_test



train_instance = Train()
evaluate_instance = Evaluate(train_instance)

x_train, y_train, x_test, y_test = load_data()

train_instance.train_neural_network(x_train, y_train)
train_instance.train_logistic_regression(x_train, y_train)
train_instance.train_random_forest(x_train, y_train)
train_instance.train_svm(x_train, y_train)
train_instance.train_knn(x_train, y_train)


evaluate_instance.evaluate_neural_network(x_test, y_test)
evaluate_instance.evaluate_logistic_regression(x_test, y_test)
evaluate_instance.evaluate_random_forest(x_test, y_test)
evaluate_instance.evaluate_svm(x_test, y_test)
evaluate_instance.evaluate_knn(x_test, y_test)


evaluate_instance.classification_report(x_test, y_test)