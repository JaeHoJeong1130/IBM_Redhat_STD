from sklearn.datasets import load_wine

import numpy as np
import pandas as pd
import time
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder


datasets = load_wine()
x = datasets.data
y = datasets.target

# print(x.shape)#(178, 13)
# print(y.shape)#(178,)
# print(np.unique(y, return_counts=True))
# print(x)
# print(y)

y_keras = to_categorical(y)

###################### 변수 선언 ############################
num = 0.5
myRand = 50
maxRand = 0
myDim = x.shape[1]
myEpochs = 100
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 300
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y_keras, test_size=0.1, random_state=94, shuffle=True,
    # stratify=y,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

# 2. 모델구성
input1 = Input(shape = (8,))
dense1 = Dense(128)(input1)
drop1 = Dropout(0.25)(dense1)
dense2 = Dense(64, activation = 'relu')(drop1)
drop2 = Dropout(0.25)(dense2)
dense3 = Dense(32, activation = 'relu')(drop2)
drop3 = Dropout(0.25)(dense3)
dense4 = Dense(16, activation = 'relu')(drop3)
drop4 = Dropout(0.25)(dense4)
output1 = Dense(3, activation = 'softmax')(drop4)
model = Model(inputs = input1, outputs = output1)

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

start = time.time()

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2, validation_split = 0.1,
                 )

end = time.time()

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print('GPU O')
else:
    print('GPU X')

print("걸린시간 : ", round(end - start, 2), "초")

# tf274cpu
# GPU X
# 걸린시간 :  2.8 초

# tf273gpu
# GPU O
# 걸린시간 :  5.91 초

# 5/5 - 0s - loss: 0.0283 - acc: 0.9931 - val_loss: 0.0081 - val_acc: 1.0000 - 19ms/epoch - 4ms/step

# 5/5 - 0s - loss: 0.0395 - acc: 0.9931 - val_loss: 0.0704 - val_acc: 0.9375 - 18ms/epoch - 4ms/step
