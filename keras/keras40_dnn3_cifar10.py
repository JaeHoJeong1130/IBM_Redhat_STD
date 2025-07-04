# CNN -> DNN

import numpy as np
import pandas as pd
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

import time
import datetime
from sklearn.metrics import accuracy_score
from tensorflow.keras.utils import to_categorical

# 1. data
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 원본 (50000, 32, 32, 3)
r_tr = x_train[:, :, :, 0]
g_tr = x_train[:, :, :, 1]
b_tr = x_train[:, :, :, 2]

r_te = x_test[:, :, :, 0]
g_te = x_test[:, :, :, 1]
b_te = x_test[:, :, :, 2]

x_train = 0.299 * r_tr + 0.587 * g_tr + 0.114 * b_tr
x_test = 0.299 * r_te + 0.587 * g_te + 0.114 * b_te

# print(x_train.shape) # (50000, 32, 32)
# print(x_test.shape) # (10000, 32, 32)

# 스케일링 
x_train = x_train/255.
x_test = x_test/255.

# x_train = (x_train - 127.5) / 127.5
# x_test = (x_test - 127.5) / 127.5

x_train = x_train.reshape(x_train.shape[0], x_train.shape[1] * x_train.shape[2])
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1] * x_test.shape[2])

# 원핫
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(sparse = False)
y_train = ohe.fit_transform(y_train)
y_test = ohe.transform(y_test)

#  모델
model = Sequential()
model.add(Dense(128, kernel_initializer='he_normal', input_dim = x_train.shape[1]))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(64, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(64, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(10, activation = 'softmax'))

# 컴파일
model.compile(loss = 'categorical_crossentropy',
              optimizer = 'adam',
              metrics = ['acc'])

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 128
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 100
count = 0

# EarlyStopping
es = EarlyStopping(monitor='val_loss', mode='min', patience=20, restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)

# ModelCheckpoint
date = datetime.datetime.now().strftime("%m%d_%H%M")
path = './_save/keras40_dnn2/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k40', date, '_', filename])
mcp = ModelCheckpoint(monitor='val_loss',
                      mode='auto', verbose=1,
                      save_best_only=True,
                      filepath=myFilepath)

# 5. 훈련
# 하이퍼파라미터
myEpochs = 2000 # ES가 있으므로 적당한 에포크 설정
myBatch = 2048  # 작은 배치 사이즈가 일반화에 유리할 수 있음

start = time.time()
hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    batch_size=myBatch,
    verbose=2,
    validation_split=0.2,
    callbacks=[es, mcp, lr] # 학습률 스케줄러 추가
)
end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {round(results[1], 4)}")

# 최종 Loss : 1.436098575592041
# 최종 Accuracy : 0.4752

# 255. 로 해봤는데도 향상 X

# 레이어 확 줄여봄
# 최종 Loss : 1.3325729370117188
# 최종 Accuracy : 0.5255

# 그레이 스케일
# 일단 효과없음
