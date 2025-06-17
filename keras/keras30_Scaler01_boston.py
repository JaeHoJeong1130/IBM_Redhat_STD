import sklearn as sk
from sklearn.datasets import load_boston
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error


# 1. data
dataset = load_boston()

x = dataset.data  # (506, 13)
y = dataset.target  # (506, )

###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myEpochs = 300
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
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

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 13))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = 10,
    restore_best_weights = True,
)

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/01_boston/'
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
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)

# myEpochs : 300, myBatch_size : 32, loss : 9.61648846, r2 : 0.86848566, max_r2 : 0.00000000
# RMSE :  3.101046126376312
# rand_state :  55

# scaler = MinMaxScaler()
# myEpochs : 300, myBatch_size : 32, loss : 10.15174389, r2 : 0.86116553, max_r2 : 0.00000000
# RMSE :  3.1861801982897826
# rand_state :  55
# scaler = StandardScaler()
# myEpochs : 300, myBatch_size : 32, loss : 7.31441355, r2 : 0.89996865, max_r2 : 0.00000000
# RMSE :  2.7045171520818223
# rand_state :  55
# scaler = MaxAbsScaler()
# myEpochs : 300, myBatch_size : 32, loss : 10.19702911, r2 : 0.86054628, max_r2 : 0.00000000
# RMSE :  3.193277994245636
# rand_state :  55
# scaler = RobustScaler()
# myEpochs : 300, myBatch_size : 32, loss : 8.93340206, r2 : 0.87782746, max_r2 : 0.00000000
# RMSE :  2.9888800372208086
# rand_state :  55
