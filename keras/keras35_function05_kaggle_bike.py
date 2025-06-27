# https://www.kaggle.com/competitions/bike-sharing-demand/leaderboard

import numpy as np
import pandas as pd
import time
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

# 1. data
path = './_data/kaggle/bike/'
# path = './/_data//kaggle//bike//'
# path = '.\\_data\\kaggle\\bike\\'
# 역슬래시 하나만 쓰는건 예약어가 많아서 불편함
# path = '.\_data\kaggle\bike\\'   # , \n, \a, \b 등 예약된 애들빼고는 다됨

# path = 'c:/study2505/_data/kaggle/bike/'

train_csv = pd.read_csv(path + 'train.csv')
test_csv = pd.read_csv(path + 'test.csv')
submission_csv = pd.read_csv(path + 'sampleSubmission.csv') # 여긴 데이트 타임 안빼는걸로

######################### 데이트타임 활용 ######################################
train_csv['datetime'] = pd.to_datetime(train_csv['datetime'])
train_csv['hour'] =  train_csv['datetime'].dt.hour
# train_csv['day'] =  train_csv['datetime'].dt.day
# train_csv['month'] =  train_csv['datetime'].dt.month
train_csv = train_csv.drop(columns=['datetime'])

test_csv['datetime'] = pd.to_datetime(test_csv['datetime'])
test_csv['hour'] =  test_csv['datetime'].dt.hour
# test_csv['day'] =  test_csv['datetime'].dt.day
# test_csv['month'] =  test_csv['datetime'].dt.month
test_csv = test_csv.drop(columns=['datetime'])

##################### x, y 분리 #########################
x = train_csv.drop(['casual', 'registered', 'count'], axis = 1) # (10886, N)
y = train_csv['count'] # (10886, )

###################### 변수 선언 ############################
num = 70
myRand = 58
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
myPatience = 500
count = 0

###################### 시작 ############################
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

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

# 2. 모델구성
input1 = Input(shape = (9,))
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

model.compile(loss = 'mse', optimizer = 'adam')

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
# 걸린시간 :  18.69 초

# tf273gpu
# GPU O
# 걸린시간 :  65.52 초

# 245/245 - 0s - loss: 4881.4834 - val_loss: 5892.0054 - 161ms/epoch - 659us/step

# 245/245 - 0s - loss: 14418.4863 - val_loss: 9910.6826 - 199ms/epoch - 812us/step
