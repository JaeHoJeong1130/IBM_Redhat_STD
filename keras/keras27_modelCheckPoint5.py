from sklearn.datasets import load_boston

import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

datasets = load_boston()

x = datasets.data
y = datasets.target

# print(x.shape)#(506, 13)
# print(y.shape)#(506,)

###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myDim = x.shape[1]
myEpochs = 300
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.8, shuffle=True,
    random_state=55,
)

scaler = MinMaxScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)


# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(10, input_dim = myDim))
model.add(Dense(11, activation = 'relu'))
model.add(Dense(12, activation = 'relu'))
model.add(Dense(13, activation = 'relu'))
model.add(Dense(1))

path = './_save/keras26/'
model.save_weights(path + 'keras26_5_save1.h5')


model.compile(loss = 'mse', optimizer = 'adam')

from tensorflow.python.keras.callbacks import ModelCheckpoint

es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = 10,
    restore_best_weights = True,
)

######################### mcp 세이브 파일명 만들기 ####################################
import datetime
date = datetime.datetime.now()
print(date)
print(type(date))
date.strftime("%m%d_%H%M")

path = './_save/keras27_mcp2/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
filepath = "".join([path, 'k27_', '_', date, filename])

path = './_save/keras27_mcp/'
mcp = ModelCheckpoint(
    monitor = 'val_loss',
    mode = 'auto',
    save_best_only=True,
    filepath = filepath
)

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es, mcp])


path = './_save/keras26/'
model.save_weights(path + 'keras27_3_save_model.h5')


loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)
