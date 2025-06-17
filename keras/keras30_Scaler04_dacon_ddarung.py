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
num = 70
myRand = 112
maxRand = 0
myEpochs = 999999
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

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 9))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

from tensorflow.keras.callbacks import EarlyStopping
es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = myPatience,
    restore_best_weights = True,
)

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/04_dacon_ddarung/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es])

######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}, patience : {myPatience}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)

######################### 파일 맹글기 ###########################
path = './_data/dacon/따릉이/'
y_submit = model.predict(test_csv)
submission_csv['count'] = y_submit

submission_csv.to_csv(path + 'submission_csv_0526_9.csv')

# myEpochs : 999999, myBatch_size : 32, loss : 1960.22814941, r2 : 0.73162771, max_r2 : 0.00000000, patience : 500
# RMSE :  44.27446374048966
# rand_state :  112

# scaler = MinMaxScaler()
# myEpochs : 999999, myBatch_size : 32, loss : 1859.41479492, r2 : 0.74542993, max_r2 : 0.00000000, patience : 500
# RMSE :  43.120932557564316
# rand_state :  112
# scaler = StandardScaler()
# myEpochs : 999999, myBatch_size : 32, loss : 2047.23828125, r2 : 0.71971527, max_r2 : 0.00000000, patience : 500
# RMSE :  45.24641686647688
# rand_state :  112
# scaler = MaxAbsScaler()
# myEpochs : 999999, myBatch_size : 32, loss : 1635.16223145, r2 : 0.77613206, max_r2 : 0.00000000, patience : 500
# RMSE :  40.43713880917846
# rand_state :  112
# scaler = RobustScaler()
# myEpochs : 999999, myBatch_size : 32, loss : 2457.03857422, r2 : 0.66361001, max_r2 : 0.00000000, patience : 500
# RMSE :  49.568525721031186
# rand_state :  112

