import numpy as np

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score, mean_squared_error

# 1.
datasets = load_diabetes()
x = datasets.data   # (442, 10)
y = datasets.target # (442, )


###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myEpochs = 1000
myBatch = 64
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

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# # 2. 모델구성 // 맹그러바
# model = Sequential()
# model.add(Dense(128, input_dim = 10))
# model.add(Dense(64, activation = 'relu'))
# model.add(Dense(32, activation = 'relu'))
# model.add(Dense(16, activation = 'relu'))
# model.add(Dense(1))

# model.compile(loss = 'mse', optimizer = 'adam')

# from tensorflow.keras.callbacks import EarlyStopping
# es = EarlyStopping(
#     monitor = 'val_loss',
#     mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
#     patience = 10,
#     restore_best_weights = False,
# )

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/03_diabetes/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

# hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
#                  verbose = 2,
#                  validation_split = 0.2,
#                  callbacks = [es, mcp])

# ######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

######################### 로드 ####################################
from tensorflow.keras.models import load_model
path = './_save/keras28_mcp/03_diabetes/'
model = load_model(path + 'keras28_MCP.h5')

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)


# myEpochs : 1000, myBatch_size : 64, loss : 3159.63964844, r2 : 0.40596285, max_r2 : 0.00000000
# RMSE :  56.21066903796373
# rand_state :  55

# myEpochs : 1000, myBatch_size : 64, loss : 3159.63964844, r2 : 0.40596285, max_r2 : 0.00000000
# RMSE :  56.21066903796373
# rand_state :  55
