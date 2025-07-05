# https://dacon.io/competitions/official/235576/overview/description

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

# pd.set_option('display.max_rows', None)  # 모든 행 표시
# pd.set_option('display.max_columns', None)  # 모든 열 표시
# pd.set_option('display.width', 1000)  # 출력 너비 설정
# pd.set_option('display.max_colwidth', None)  # 긴 문자열 표시

# 1.
path = './_data/dacon/따릉이/'
train_csv = pd.read_csv(path + 'train.csv', index_col = 0)
# print(train_csv)    # [1459 rows x 10 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0)
#print(test_csv)     # [715 rows x 9 columns]
submission_csv = pd.read_csv(path + 'submission.csv', index_col = 0)
# print(submission_csv)     # [715 rows x 1 columns]

# print(train_csv.info())
# print(train_csv.describe())
# print(train_csv.isna().sum())

####################################### 결측치 처리 1. 삭제 ##########################################

# train_csv = train_csv.dropna()  # [1328 rows x 10 columns]
# print(train_csv)

####################################### 결측치 처리 2. 평균값 넣기 + 추정값 넣기 ##########################################

train_csv = train_csv.fillna(train_csv.mean())
# print(train_csv)

# id 936 -> 1420
train_csv.iloc[934, 1] = 11.5
train_csv.iloc[934, 2] = 0.0
train_csv.iloc[934, 3] = 1
train_csv.iloc[934, 4] = 74
train_csv.iloc[934, 5] = 2000
train_csv.iloc[934, 6] = 0.026
train_csv.iloc[934, 7] = 26
train_csv.iloc[934, 8] = 22

# id 1553
train_csv.iloc[1035, 2] = 1.0

train_csv.to_csv(path + 'new_train.csv')
# train 데이터 바꿔주기
train_csv = pd.read_csv(path + 'new_train.csv', index_col = 0)

####################################### 테스트 데이터도 결측 ##########################################
test_csv = test_csv.fillna(test_csv.mean())
# print(test_csv)

# id 1096
test_csv.iloc[653, 2] = 1.0

test_csv.to_csv(path + 'new_test.csv')
# test 데이터 바꿔주기
test_csv = pd.read_csv(path + 'new_test.csv', index_col = 0)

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

###################### 시작 ############################
x = train_csv.drop(['count'], axis = 1)
y = train_csv['count']  # count 컬럼만 빼서 y에 넣음

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1, 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1, 1)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Conv2D(32, (1, 1), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(32, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal'))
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
model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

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
# 걸린시간 :  3.71 초

# tf273gpu
# GPU O
# 걸린시간 : 9.75 초


# 33/33 - 0s - loss: 264.1343 - val_loss: 1692.1239
# 33/33 - 0s - loss: 2626.0222 - val_loss: 2197.0315

# 걸린시간 :  17.19 초
# 최종 Loss :  1431.17529296875
