from sklearn.datasets import fetch_covtype

import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

datasets = fetch_covtype()

x = datasets.data
y = datasets.target

# print(x.shape)#(581012, 54)
# print(y.shape)#(581012,)
# print(np.unique(y, return_counts=True))
# (array([1, 2, 3, 4, 5, 6, 7]), array([211840, 283301,  35754,   2747,   9493,  17367,  20510],
#       dtype=int64))

y_keras = pd.get_dummies(y)

###################### 변수 선언 ############################
num = 0.5
myRand = 123
maxRand = 0
myDim = x.shape[1]
myEpochs = 999999
myBatch = 2048
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 30
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y_keras, test_size=0.1, random_state=45, shuffle=True,
    # stratify=y,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

model = Sequential()
model.add(Dense(128, input_dim=myDim))
model.add(BatchNormalization())
model.add(Dense(64, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(32, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(16, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(7, activation='softmax'))


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

es = EarlyStopping(monitor = 'val_loss', mode = 'min', patience = myPatience,
                   restore_best_weights = True,
                   )

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/10_fetch_covtype/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2, validation_split = 0.1, callbacks = [es],
                 )

######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

results = model.evaluate(x_test, y_test)
y_predict = np.round(model.predict(x_test))
accScore = accuracy_score(y_test, y_predict)

print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, MaxAcc : {MaxAccScore}")


# patience : 30, myBatch_size : 2048, loss : 0.4647589921951294, acc : 0.8049, MaxAcc : 0

# scaler = MinMaxScaler()
# patience : 30, myBatch_size : 2048, loss : 0.47615528106689453, acc : 0.7968, MaxAcc : 0
# scaler = StandardScaler()
# patience : 30, myBatch_size : 2048, loss : 0.46774688363075256, acc : 0.8038, MaxAcc : 0
# scaler = MaxAbsScaler()

# scaler = RobustScaler()


