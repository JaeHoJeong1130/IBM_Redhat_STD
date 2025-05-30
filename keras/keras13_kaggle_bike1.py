# https://www.kaggle.com/competitions/bike-sharing-demand/leaderboard

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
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

# print(train_csv)
# print(test_csv)
# print(train_csv.shape)      # (10886, 11)
# print(test_csv.shape)       # (6493, 8)
# print(submission_csv.shape) # (6493, 1)

# print(train_csv.columns)
# print(test_csv.columns)
# print(submission_csv.columns)


# print(train_csv.info())
# print(train_csv.isnull().sum()) # 결측치 없음
# print(test_csv.isna().sum())    # 결측치 없음

# print(train_csv.describe())

# exit()

##################### x, y 분리 #########################
x = train_csv.drop(['casual', 'registered', 'count'], axis = 1) # (10886, N)
y = train_csv['count'] # (10886, )

###################### 변수 선언 ############################
num = 70
myRand = 55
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
count = 0

######################### 랜덤 맛집 ############################
# while rmse > num:
#     x_train, x_test, y_train, y_test = train_test_split(
#         x, y,
#         test_size = 0.1,
#         random_state = myRand
#     )
    
#     model = Sequential()
#     model.add(Dense(128, input_dim = 8, activation = 'relu'))
#     model.add(Dense(64, activation = 'relu'))
#     model.add(Dense(32, activation = 'relu'))
#     model.add(Dense(16, activation = 'relu'))
#     model.add(Dense(1, activation = 'relu'))
    
#     model.compile(loss = 'mse', optimizer = 'adam')
    
#     model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch, verbose = 0)
#     loss = model.evaluate(x_test, y_test)
#     result = model.predict(([x_test]))
#     r2 = r2_score(y_test, result)
    
#     if r2 < 0: # 훈련 값 잘못됐으면 다시 훈련
#         print('BAD TRAIN')
#         continue
    
#     if maxR2 < r2:
#         maxR2 = r2
#         maxRand = myRand
        
#     if minRmse > rmse:
#         minRmse = rmse       

#     print(f"myEpochs : {myEpochs}, batch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, maxR2 : {maxR2:.8f}")
    
#     rmse = RMSE(y_test, result)
#     print('RMSE : ', rmse)
#     print('minRMSE : ', minRmse)
#     print('rand_state : ', myRand)
#     print('maxRand : ', maxRand)
#     myRand = myRand + 1
    
    
######################################찾은 랜덤으로 제일 좋은 값 구하기####################################################################
while rmse > num:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.1,
        random_state=myRand
    )

    # 2. 모델구성 // 맹그러바
    model = Sequential()
    model.add(Dense(128, input_dim = 9))
    model.add(Dense(64, activation = 'relu'))
    model.add(Dense(32, activation = 'relu'))
    model.add(Dense(16, activation = 'relu'))
    model.add(Dense(1, activation = 'relu'))
    
    model.compile(loss = 'mse', optimizer = 'adam')
    
    epochCount += myEpochs
    model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch, verbose = 0)
    loss = model.evaluate(x_test, y_test)
    result = model.predict(([x_test]))
    r2 = r2_score(y_test, result)
    
    if r2 < 0: # 훈련 값 잘못됐으면 다시 훈련
        print('BAD TRAIN')
        continue
    
    if maxR2 < r2:
        maxR2 = r2
         
    print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")
    
    rmse = RMSE(y_test, result)
    print('RMSE : ', rmse)
    print('rand_state : ', myRand)
    
    count = count + 1
    lossAVG = (lossAVG * (count - 1) + loss) / count
    print('loss AVG : ', lossAVG)
    

######################### 파일 맹글기 ###########################

y_submit = model.predict(test_csv)

submission_csv['count'] = y_submit

submission_csv.to_csv(path + 'submission_csv_0523_1.csv', index=False)

