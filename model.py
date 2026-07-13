import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy

class Model:
    def __init__(self, input_shape):
        self.model = Sequential()
        self.input_shape = input_shape
    
    def build_model(self):
        self.model.add(Dense(128, activation='relu', input_shape=(self.input_shape,)))
        # self.model.add(BatchNormalization())
        # self.model.add(Dropout(0.5))
        self.model.add(Dense(64, activation='relu'))
        # self.model.add(BatchNormalization())
        # self.model.add(Dropout(0.5))
        self.model.add(Dense(32, activation='relu'))
        # self.model.add(BatchNormalization())
        # self.model.add(Dropout(0.5))
        self.model.add(Dense(1, activation='sigmoid'))

        optimizer = Adam(learning_rate=0.001)
        loss = BinaryCrossentropy()
        self.model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

