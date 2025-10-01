from sklearn.datasets import load_wine

import numpy as np
import pandas as pd
import random

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

seed = 123
# random.random(seed)
np.random.seed(seed)

datasets = load_wine()
x = datasets.data
y = datasets['target']
# print(x.shape, y.shape)
# print(np.unique(y, return_counts=True))
# print(y)

x = x[:-40]
y = y[:-40]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=123, train_size=0.8, shuffle=True,
    stratify=y,
)

print()

from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
ros = RandomOverSampler(random_state=seed,
                        sampling_strategy={0:500, 1:500, 2:500},
                        )
x_train, y_train = ros.fit_resample(x_train, y_train)


model = Sequential()
model.add(Dense(10, activation='relu', input_shape=(13,)))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy',
              optimizer='adam', metrics=['acc'])

model.fit(x_train, y_train,
          epochs = 100,
          )

results = model.evaluate(x_test, y_test)

y_pred = model.predict(x_test)

y_pred = np.argmax(y_pred, axis=1)
print(y_pred)
print(y_pred.shape)

acc = accuracy_score(y_pred, y_test)
f1 = f1_score(y_pred, y_test, average='macro')
print(f'acc {acc}, f1 {f1}')

# acc 0.9285714285714286, f1 0.6418390804597701

# ROS
# acc 0.9642857142857143, f1 0.9740129935032483
