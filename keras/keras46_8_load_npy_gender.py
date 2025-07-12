# https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition/data

import numpy as np
import pandas as pd
import math
import time

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

###############################################################################
################################# 변수 선언 ####################################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 111111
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
myPatience = 100
count = 0
# IGBatch = 2

################################# 이미지 전처리 #############################################

#################################  LOAD #############################################
np_path = 'c:/study2505/_data/_save_npy/keras46/men_women/'

x = np.load(np_path + "x_1.npy")
y = np.load(np_path + "y_1.npy")

##############################################################################
############################### train / test ##################################
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

############################## train / valid ################################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y_train,
)

###############################################################################
################################# Model #######################################

model = Sequential()
model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.4))

model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

model.add(Conv2D(32, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(32, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(1, activation = 'sigmoid'))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss = 'binary_crossentropy',
            optimizer = 'adam',
            metrics = ['acc'])

# EarlyStopping
es1 = EarlyStopping(monitor='val_loss', mode='min', patience=myPatience, 
                    restore_best_weights=True, verbose=1)
es2 = EarlyStopping(monitor='val_acc', mode='max', patience=myPatience, 
                    restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=90, verbose=1)


hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    batch_size = myBatch,
    verbose=2,
    validation_data=(x_valid, y_valid),
    callbacks=[es1, lr] # 학습률 스케줄러 추가
)

###############################################################################
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)

y_predict = model.predict(x_test)
# 확률 값을 이진 값(0 또는 1)으로 변환
y_predict = np.round(y_predict)
print(y_predict)

accScore = accuracy_score(y_test, y_predict)

print(f"최종 Loss : {results[0]}")
print(f"최종 Acc : {round(accScore, 8)}")
print("최종 rand : ", myRand)

###############################################################################
################################# 마지막 작업 ###################################
import datetime
date = datetime.datetime.now()
data_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = './_save/keras46/men_women/'
model.save(MWpath + data_str + 'model_weights.h5')


# 최종 Loss : 0.6330627799034119
# 최종 Acc : 0.6102719
# 최종 rand :  190

# 최종 Loss : 0.6794010400772095
# 최종 Acc : 0.65861027
# 최종 rand :  190

# 0616_1616model_weights
# 최종 Loss : 0.53010493516922
# 최종 Acc : 0.74626866
# 최종 rand :  190
