from sklearn.datasets import fetch_covtype

import sklearn as sk
import numpy as np
import time
import tensorflow as tf
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

datasets = fetch_covtype()

x = datasets.data
y = datasets.target

# print(x.shape)#(581012, 54)
# print(y.shape)#(581012,)
# print(np.unique(y, return_counts=True))
# (array([1, 2, 3, 4, 5, 6, 7]), array([211840, 283301,  35754,   2747,   9493,  17367,  20510],
#       dtype=int64))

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

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1, 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1, 1)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Conv2D(4, (1, 1), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(4, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.25))

model.add(Conv2D(8, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(8, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.3))

# model.add(Conv2D(128, (1, 1), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(Conv2D(128, (1, 1), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
# model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(16, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(7, activation = 'softmax'))


model.compile(loss = 'categorical_crossentropy', optimizer = 'adam')

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lrPatience, verbose=1)

start = time.time()

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks=[es],
                 )

end = time.time()

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print("걸린시간 : ", round(end - start, 2), "초")
print(f"최종 Loss : ", results)

# tf274cpu
# GPU X
# 걸린시간 : 22.14 초

# tf273gpu 얘는 이거 안되길래 tf290으로함
# GPU O
# 걸린시간 :  51.17 초

# 460/460 - 1s - loss: 0.3479 - acc: 0.8574 - val_loss: 0.3670 - val_acc: 0.8483 - 1s/epoch - 3ms/step

# 460/460 - 2s - loss: 0.6007 - acc: 0.7521 - val_loss: 0.5159 - val_acc: 0.7808 - 2s/epoch - 3ms/step

# 걸린시간 :  966.65 초
# 최종 Loss :  0.702662467956543
