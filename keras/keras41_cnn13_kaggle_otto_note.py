"""
# https://www.kaggle.com/competitions/otto-group-product-classification-challenge/overview

import numpy as np
import pandas as pd
import time
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.metrics import AUC

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight

path = './_data/kaggle/otto/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [200000 rows x 201 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [200000 rows x 200 columns]
submission_csv = pd.read_csv(path + 'sampleSubmission.csv')

##################### 결측치 확인 -> 없음 ######################
# print(train_csv.isnull().sum().sum())
# print(test_csv.isnull().sum().sum())

############################## x, y ############################
# 제거할 컬럼
# deleteCol = []
# train_csv = train_csv.drop(deleteCol, axis = 1)
# test_csv = test_csv.drop(deleteCol, axis = 1)

# x, y 생성
x = train_csv.drop(['target'], axis = 1)
y = train_csv['target']

# print(pd.value_counts(y))
# Class_2    16122
# Class_6    14135
# Class_8     8464
# Class_3     8004
# Class_9     4955
# Class_7     2839
# Class_5     2739
# Class_4     2691
# Class_1     1929

##################### 원 핫 인코딩 ##############################
y = pd.get_dummies(y)

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 100000
myBatch = 1024
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 100
lrPatience = 20
count = 0

#################### 1. 초기 분할 (학습+검증용 / 최종 테스트용) #################################
# 기존 코드에서 이 부분이 x_train, x_test, y_train, y_test를 만듭니다.
# 이름을 명확히 하기 위해 x_temp_train, y_temp_train으로 받겠습니다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

#################### 2. 검증 데이터 분할  #####################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size=0.1, random_state=myRand, shuffle=True,
    stratify=y_train,
)

# 셔플 한번
x_train, y_train = shuffle(x_train, y_train, random_state=myRand)

############################## 3. Scaler 적용 ###################################
scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

x_train = scaler.fit_transform(x_train)
# 검증 데이터와 테스트 데이터에는 transform만 적용
x_valid = scaler.transform(x_valid)
x_test = scaler.transform(x_test)

test_csv = scaler.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링

############################### 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1, 1)
x_valid = x_valid.reshape(x_valid.shape[0], x_valid.shape[1], 1, 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1, 1)

test_csv = test_csv.reshape(test_csv.shape[0], test_csv.shape[1], 1, 1) # 제출용 test_csv도 동일하게 reshape

############################### 5. Model ################################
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
model.add(Dense(9, activation = 'softmax'))

model.compile(loss = 'categorical_crossentropy', optimizer = 'adam',
              metrics = ['acc'])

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

threshold = 0.5 # 낮출수록 Recall 증가, 높이면 Precision 증가

print("걸린시간 : ", round(end - start, 2), "초")
print(f"최종 Loss : ", results[0], "최종 Acc : ", round(results[1], 8))

######################### 파일 맹글기 ###########################
import datetime
date = datetime.datetime.now()
data_str = date.strftime("%m%d_%H%M")

######################### 마지막 세이브 ####################################
MWpath = './_save/keras41/13_kaggle_otto/'
model.save(MWpath + data_str + 'model_weights.h5')

Fpath = './_data/kaggle/otto/'

filename = '.csv'
myFilepath = "".join([Fpath, 'sample_submission_', data_str, filename])

y_submit_probabilities = model.predict(test_csv)

submission_csv.iloc[:, 1:] = y_submit_probabilities

submission_csv.to_csv(myFilepath, index=False)

print(data_str)

# 걸린시간 :  1532.08 초
# 최종 Loss :  0.5009645819664001


"""

""" 점수 기록
scaler = MinMaxScaler()
최종 Loss :  0.5094742774963379 최종 Acc :  0.80817711

scaler = StandardScaler()
최종 Loss :  0.5070971250534058 최종 Acc :  0.81011635
0612_2038

scaler = MaxAbsScaler()
최종 Loss :  0.50042724609375 최종 Acc :  0.81415641
0612_2101

"""
