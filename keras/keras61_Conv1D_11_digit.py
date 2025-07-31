from sklearn.datasets import load_digits

import sklearn as sk
import numpy as np
import time
import tensorflow as tf
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score

import matplotlib.pyplot as plt

datasets = load_digits()

x = datasets.data
y = datasets.target

print(x.shape)#(1797, 64)
print(y.shape)#(1797,)
# print(np.unique(y, return_counts=True))

x = x.reshape(1797, 8, 8)

y_keras = pd.get_dummies(y)
###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 256
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 50
lrPatience = 10
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y_keras, test_size=0.1, random_state=45, shuffle=True,
    # stratify=y,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
scaler = MaxAbsScaler()
# scaler = RobustScaler()

# scaler.fit(x_train)
# x_train = scaler.transform(x_train)
# x_test = scaler.transform(x_test)
x_train = (x_train - 8.) / 8.
x_test = (x_test - 8.) / 8.

# 리쉐이프 (필요없음)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Conv1D(filters = 10, kernel_size = 2, 
                 padding = 'same', input_shape = (x_train.shape[1], x_train.shape[2]),
                 activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Conv1D(9, 2, activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(10, activation = 'softmax'))


model.compile(loss = 'categorical_crossentropy', optimizer = 'adam')

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lrPatience, verbose=1)

start = time.time()

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks=[es, lr],
                 )

end = time.time()

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)
y_predict = np.round(model.predict(x_test))
accScore = accuracy_score(y_test, y_predict)

print("걸린시간 : ", round(end - start, 2), "초")
print(f"최종 Loss : ", results)

# patience : 30, myBatch_size : 2048, loss : 0.07181207090616226, acc : 0.9611, MaxAcc : 0

# 걸린시간 :  23.01 초
# 최종 Loss :  0.021181998774409294

####################### Conv1D ###############################
# 최종 Loss :  0.299890398979187
