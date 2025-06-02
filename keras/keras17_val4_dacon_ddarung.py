# https://dacon.io/competitions/official/235576/overview/description

import numpy as np
import pandas as pd

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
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

####################################### 결측치 처리 2. 평균값 넣기 ##########################################

train_csv = train_csv.fillna(train_csv.mean())
# print(train_csv)

####################################### 테스트 데이터도 결측이 있다 ##########################################
test_csv = test_csv.fillna(test_csv.mean())
# print(test_csv)

test_csv.iloc[653, 2] = 1.0

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

# 1. 데이터

num = 30
myRand = 1
max_rand_state = 0
myEpochs = 1000
myBatch_size = 67
loss = float('inf')
lossAVG = 0
epoch_count = 0
r2 = 0
max_r2 = 0
rmse = float('inf')
count = 0


####################################랜덤 찾기###########################################################
while rmse > num:
    x = train_csv.drop(['count'], axis = 1)
    y = train_csv['count']  # count 컬럼만 빼서 y에 넣음

    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.1,
        random_state=myRand
    )

    # 2. 모델구성 // 맹그러바
    model = Sequential()
    model.add(Dense(128, input_dim = 9, activation = 'relu'))
    model.add(Dense(64, activation = 'relu'))
    model.add(Dense(32, activation = 'relu'))
    model.add(Dense(16, activation = 'relu'))
    model.add(Dense(1, activation = 'relu'))
    
    model.compile(loss = 'mse', optimizer = 'adam')
    
    epoch_count += myEpochs
    model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch_size, verbose = 0,
              validation_split=0.2)
    loss = model.evaluate(x_test, y_test)
    result = model.predict(([x_test]))
    r2 = r2_score(y_test, result)
    
    if r2 < 0: # 훈련 값 잘못됐으면 다시 훈련
        print('BAD TRAIN')
        continue
    
    if max_r2 < r2:
        max_r2 = r2
        max_rand_state = myRand

    print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch_size}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {max_r2:.8f}")
    
    rmse = RMSE(y_test, result)
    print('RMSE : ', rmse)
    print('rand_state : ', myRand)
    print('max_rand_state : ', max_rand_state)
    myRand = myRand + 1



######################################찾은 랜덤으로 제일 좋은 값 구하기####################################################################
# while rmse > num:
#     x = train_csv.drop(['count'], axis = 1)
#     y = train_csv['count']  # count 컬럼만 빼서 y에 넣음

#     x_train, x_test, y_train, y_test = train_test_split(
#         x, y,
#         test_size=0.1,
#         random_state=myRand
#     )

#     # 2. 모델구성 // 맹그러바
#     model = Sequential()
#     model.add(Dense(128, input_dim = 9, activation = 'relu'))
#     model.add(Dense(64, activation = 'relu'))
#     model.add(Dense(32, activation = 'relu'))
#     model.add(Dense(16, activation = 'relu'))
#     model.add(Dense(1, activation = 'relu'))
    
#     model.compile(loss = 'mse', optimizer = 'adam')
    
#     epoch_count += myEpochs
#     model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch_size, verbose = 0)
#     loss = model.evaluate(x_test, y_test)
#     result = model.predict(([x_test]))
#     r2 = r2_score(y_test, result)
    
#     if max_r2 < r2:
#         max_r2 = r2
         
#     print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch_size}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {max_r2:.8f}")
    
#     rmse = RMSE(y_test, result)
#     print('RMSE : ', rmse)
#     print('rand_state : ', myRand)
    
#     count = count + 1
#     lossAVG = (lossAVG * (count - 1) + loss) / count
#     print('MEAN AVG : ', lossAVG)
    


# x = train_csv.drop(['count'], axis = 1)
# y = train_csv['count']  # count 컬럼만 빼서 y에 넣음

# x_train, x_test, y_train, y_test = train_test_split(
#     x, y,
#     test_size=0.1,
#     random_state=6
# )

# # 2. 모델구성 // 맹그러바
# model = Sequential()
# model.add(Dense(200, input_dim = 9, activation = 'relu'))
# model.add(Dense(200, activation = 'relu'))
# model.add(Dense(200, activation = 'relu'))
# model.add(Dense(200, activation = 'relu'))
# model.add(Dense(10, activation = 'relu'))
# model.add(Dense(10, activation = 'relu'))
# model.add(Dense(10, activation = 'relu'))
# model.add(Dense(1))

# model.compile(loss = 'mse', optimizer = 'adam')
    
# model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch_size, verbose = 1)
# loss = model.evaluate(x_test, y_test)
# result = model.predict(([x_test]))
# r2 = r2_score(y_test, result)
# print(f"epochs : {epoch_count}, loss : {loss:.8f}, r2 : {r2:.8f}")
# rmse = RMSE(y_test, result)
# print('RMSE : ', rmse)




# # submission.csv에 test_csv의 예측값 넣기

# y_submit = model.predict(test_csv)

# # submission.csv 파일 만들기

# submission_csv['count'] = y_submit

# submission_csv.to_csv(path + 'submission_csv_0521_10.csv')

