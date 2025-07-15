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
myBatch = 150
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
IGBatch = 64

###############################################################################
####################### ImageDataGenerator ###################################

#################################  LOAD #############################################
np_path = 'c:/study2505/_data/_save_npy/'

x = np.load(np_path + "keras50_01_x_train.npy")
y = np.load(np_path + "keras50_01_y_train.npy")

x_for_sub = np.load(np_path + "keras50_01_x_test.npy")

######################################################################################
#################################### 데이터 증폭 #######################################
augment_datagen = ImageDataGenerator(
    # rescale = 1./255,       # 스케일링 정규화
    horizontal_flip = True,   # 수평 뒤집기, 좌우반전 <- 데이터 증폭 또는 변환
    # vertical_flip = True,     # 수직 뒤집기, 상하반전 <- 데이터 증폭 또는 변환
    width_shift_range = 0.1,  # 평행이동 10%
    # height_shift_range = 0.1,
    rotation_range = 15,
    # zoom_range = 1.2,
    # shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    # fill_mode = 'nearest'
)

augment_size = 16000

# print(x.shape) # (25000, 400, 400, 1)
# print(y.shape) # (25000,)

randidx = np.random.randint(x.shape[0], size = augment_size) # 0~24999

x_augmented = x[randidx].copy() # 원래변수가 절대 변하지 않아야 하는경우에 안전빵으로 copy
y_augmented = y[randidx].copy()

# print(x_augmented)
# print(x_augmented.shape) # (16000, 400, 400, 1)
# print(y_augmented.shape) # (16000,)

xy_augmented = augment_datagen.flow(
    x_augmented,        # x데이터
    y_augmented,        # y데이터 생성
    batch_size = augment_size,
    shuffle = False,
).next()

x = np.concatenate((x, x_augmented))
y = np.concatenate((y, y_augmented))

###############################################################################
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
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.4))

# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
# model.add(Dropout(0.4))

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
es1 = EarlyStopping(monitor='val_loss', mode='min', patience=40, 
                    restore_best_weights=True, verbose=1)
es2 = EarlyStopping(monitor='val_acc', mode='max', patience=40, 
                    restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1)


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

# accScore = accuracy_score(y_test, y_predict)

print(f"최종 Loss : {results[0]}")
# print(f"최종 Acc : {round(accScore, 8)}")
print("최종 rand : ", myRand)

###############################################################################
################################# 마지막 작업 ###################################
import datetime
date = datetime.datetime.now()
data_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = './_save/keras50/cat_dog/'
model.save(MWpath + data_str + 'model_weights.h5')

############################### submission 저장 ####################################
Fpath = './_data/kaggle/cat_dog/test2/temp/'
filename = '.csv'
myFilepath = "".join([Fpath, 'sample_submission_', data_str, filename])

submission_csv = pd.read_csv(Fpath + 'sample_submission.csv')

y_submit = model.predict(x_for_sub) # 스케일링된 test_csv 사용
submission_csv['label'] = y_submit

submission_csv.to_csv(myFilepath, index=False)

print(data_str)

#################################################################
# 최종 Loss : 0.20506079494953156
# 최종 rand :  190
# 0617_1610
