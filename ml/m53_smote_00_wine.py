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
# print(np.unique(y, return_counts=True))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, random_state=123, train_size=0.8, shuffle=True,
    stratify=y,
)

# SMOTE
# 쌤꺼는 imblearn 0.12.4 sklearn 1.6.1
from imblearn.over_sampling import SMOTE
import sklearn as sk
smote = SMOTE(random_state=seed,
              k_neighbors=5,
            #   sampling_strategy='auto', # 디폴트
            #   sampling_strategy=0.75, # 최대값의 75% 지정
            sampling_strategy={0:5000, 2:5000, 1:5000},
            # (array([0, 1, 2]), array([50, 53, 53]))
            # n_jobs=-1, # 0.13에서는 삭제됨
              )
x_train, y_train = smote.fit_resample(x_train, y_train)


model = Sequential()
model.add(Dense(10, input_shape=(13,)))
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
