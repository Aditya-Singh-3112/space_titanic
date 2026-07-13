from model import Model
from ml import LogisticRegressionModel, RandomForestModel, SVMModel, KNNModel
from constants import CLEANED_TRAIN_PATH, CLEANED_TEST_PATH, TARGET_COLUMN, FEATURE_COLUMNS, EPOCHS, BATCH_SIZE
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

train_data = pd.read_csv(CLEANED_TRAIN_PATH)
test_data = pd.read_csv(CLEANED_TEST_PATH)

def load_data():
    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data[TARGET_COLUMN]
    X_test = test_data[FEATURE_COLUMNS]
    y_test = test_data[TARGET_COLUMN]
    return X_train, y_train, X_test, y_test

class Train:
    def __init__(self):
        self.neuralNetwork = Model(input_shape=9)
        self.LogisticRegression = LogisticRegressionModel()
        self.RandomForest = RandomForestModel()
        self.SVM = SVMModel()
        self.KNN = KNNModel()
    
    def train_neural_network(self, X_train, y_train):
        self.neuralNetwork.build_model()
        self.neuralNetwork.model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.2)
    
    def train_logistic_regression(self, X_train, y_train):
        self.LogisticRegression.train(X_train, y_train)
    
    def train_random_forest(self, X_train, y_train):
        self.RandomForest.train(X_train, y_train)
    
    def train_svm(self, X_train, y_train):
        self.SVM.train(X_train, y_train)
    
    def train_knn(self, X_train, y_train):
        self.KNN.train(X_train, y_train)
    
class Evaluate:
    def __init__(self, train_instance):
        self.train_instance = train_instance
    
    def evaluate_neural_network(self, X_test, y_test):
        loss, accuracy = self.train_instance.neuralNetwork.model.evaluate(X_test, y_test)
        return loss, accuracy
    
    def evaluate_logistic_regression(self, X_test, y_test):
        predictions = self.train_instance.LogisticRegression.predict(X_test)
        accuracy = (predictions == y_test).mean()
        return accuracy
    
    def evaluate_random_forest(self, X_test, y_test):
        predictions = self.train_instance.RandomForest.predict(X_test)
        accuracy = (predictions == y_test).mean()
        return accuracy
    
    def evaluate_svm(self, X_test, y_test):
        predictions = self.train_instance.SVM.predict(X_test)
        accuracy = (predictions == y_test).mean()
        return accuracy
    
    def evaluate_knn(self, X_test, y_test):
        predictions = self.train_instance.KNN.predict(X_test)
        accuracy = (predictions == y_test).mean()
        return accuracy

    def classification_report(self, X_test, y_test):
        models = {
            "Neural Network": self.train_instance.neuralNetwork.model,
            "Logistic Regression": self.train_instance.LogisticRegression.model,
            "Random Forest": self.train_instance.RandomForest.model,
            "SVM": self.train_instance.SVM.model,
            "KNN": self.train_instance.KNN.model
        }
        
        for model_name, model in models.items():
            if model_name == "Neural Network":
                predictions = (model.predict(X_test) > 0.5).astype("int32")
            else:
                predictions = model.predict(X_test)
            
            print(f"Classification Report for {model_name}:")
            print(classification_report(y_test, predictions))
            print(f"Confusion Matrix for {model_name}:")
            print(confusion_matrix(y_test, predictions))
            print("\n")