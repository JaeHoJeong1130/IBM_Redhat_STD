import numpy as np
import pandas as pd
import tensorflow as tf
import time

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.datasets import load_breast_cancer

# 1. data
datasets = load_breast_cancer()
# print(datasets.DESCR)   # 569, 30

x = datasets.data
y = datasets.target

# 0과 1의 개수가 몇개인지 찾아보기
# print(np.unique(y, return_counts=True))
# (array([0, 1]), array([212, 357], dtype=int64))

# print(pd.value_counts(y))
# print(pd.Series(y).value_counts()) 위랑 같은식
# 1    357
# 0    212
# Name: count, dtype: int64

###################### 변수 선언 ############################
num = 70
myRand = 112
maxRand = 0
myEpochs = 100
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
myPatience = 200
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=7275,
    shuffle=True,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

print(x_train.shape, x_test.shape)
print(y_train.shape, y_test.shape)

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

# 2. 모델구성
input1 = Input(shape = (30,))
dense1 = Dense(128)(input1)
drop1 = Dropout(0.25)(dense1)
dense2 = Dense(64, activation = 'relu')(drop1)
drop2 = Dropout(0.25)(dense2)
dense3 = Dense(32, activation = 'relu')(drop2)
drop3 = Dropout(0.25)(dense3)
dense4 = Dense(16, activation = 'relu')(drop3)
drop4 = Dropout(0.25)(dense4)
output1 = Dense(1)(drop4)
model = Model(inputs = input1, outputs = output1)

# 3. 컴파일, 훈련
model.compile(loss = 'binary_crossentropy', optimizer = 'adam',
              metrics = ['acc'])

start = time.time()

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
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
# 걸린시간 :  2.9 초

# tf273gpu
# GPU O
# 걸린시간 : 5.7 초

# 10/10 - 0s - loss: 1.1845e-04 - acc: 1.0000 - val_loss: 0.1057 - val_acc: 0.9750 - 17ms/epoch - 2ms/step

# 10/10 - 0s - loss: 0.0182 - acc: 0.9906 - val_loss: 0.1677 - val_acc: 0.9625 - 33ms/epoch - 3ms/step
