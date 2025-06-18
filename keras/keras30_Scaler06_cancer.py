import numpy as np
import pandas as pd
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.datasets import load_breast_cancer

start_time = time.time()    # 현재 시간을 반환, 시작 시간

# 1. data
datasets = load_breast_cancer()
# print(datasets.DESCR)   # 569, 30

x = datasets.data
y = datasets.target

# 0과 1의 개수가 몇개인지 찾아보기
# print(np.unique(y, return_counts=True))
# (array([0, 1]), array([212, 357], dtype=int64))

# print(pd.value_counts(y))
# print(pd.Series(y).value_counts()) 위랑 같은식
# 1    357
# 0    212
# Name: count, dtype: int64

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
myPatience = 200
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    random_state=7275,
    shuffle=True,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

print(x_train.shape, x_test.shape)
print(y_train.shape, y_test.shape)

# 2. 모델구성
model = Sequential()
model.add(Dense(128, input_dim = 30))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1, activation = 'sigmoid'))

# 3. 컴파일, 훈련
model.compile(loss = 'binary_crossentropy', optimizer = 'adam',
              metrics = ['acc'])

es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = myPatience,
    restore_best_weights = True,
)

######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/06_cancer/'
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

end_time = time.time()
t0 = round(end_time - start_time, 2)
print('걸린 시간 : ', t0, '초')

# 4. 평가, 예측
results = model.evaluate(x_test, y_test)
y_predict = model.predict(x_test)

y_predict = np.round(y_predict)

print('loss : ', results[0])
print('acc : ', round(results[1], 4))

accScore = accuracy_score(y_test, y_predict)

print('accScore : ', accScore)

# loss :  0.02493898756802082
# acc :  1.0
# accScore :  1.0

# scaler = MinMaxScaler()
# loss :  0.016748160123825073
# acc :  1.0
# accScore :  1.0
# scaler = StandardScaler()
# loss :  0.05883264169096947
# acc :  0.9766
# accScore :  0.9766081871345029
# scaler = MaxAbsScaler()
# loss :  0.019128363579511642
# acc :  0.9942
# accScore :  0.9941520467836257
# scaler = RobustScaler()
# loss :  0.05730945244431496
# acc :  0.9649
# accScore :  0.9649122807017544

