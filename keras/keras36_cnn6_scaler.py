import numpy as np
import pandas as pd

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout

import time

from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# print(x_train.shape, y_train.shape) # (60000, 28, 28) (60000,)
# print(x_test.shape, y_test.shape) # (10000, 28, 28) (10000,)

###################### scaler ############################
# # 스케일링 1
# x_train = x_train.reshape(60000* 28*28, 1)
# x_test = x_test.reshape(x_test.shape[0]* x_test.shape[1]*x_test.shape[2], 1)

# scaler = MinMaxScaler()

# x_train = scaler.fit_transform(x_train)
# x_test = scaler.transform(x_test)

# print(np.max(x_train))
# print(np.max(x_test))


# # 스케일링 2. #### 정규화 (많이 쓴다)
# x_train = x_train/255.
# x_test = x_test/255.

# 스케일링 3. (많이 쓴다) (제일 좋았음)
x_train = (x_train - 200.5) / 127.5
x_test = (x_test - 200.5) / 127.5


x_train = x_train.reshape(60000, 28, 28, 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2], 1)

y_train = pd.get_dummies(y_train)
y_test = pd.get_dummies(y_test)


model = Sequential()
model.add(Conv2D(filters = 64, kernel_size = (3, 3), strides = 2, input_shape = (x_train.shape[1], x_train.shape[2], 1)))
model.add(Conv2D(filters = 32, kernel_size = (3, 3), activation = 'relu'))
model.add(Dropout(0.2))
model.add(Conv2D(16, (3, 3), activation = 'relu'))
model.add(Flatten()) # 플래튼은 펴주기만 하고 바이어스가 없음
model.add(Dense(units = 16, activation = 'relu'))
model.add(Dropout(0.2))
model.add(Dense(units = 16, activation = 'relu'))
model.add(Dense(units = 10, activation = 'softmax'))

model.compile(loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['acc'])

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 128
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 100
count = 0

###################### ES ############################
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
es = EarlyStopping(monitor = 'val_loss', mode = 'min', patience = myPatience, restore_best_weights=True, verbose = 1)

######################### mcp 세이브 파일명 만들기 ####################################
from tensorflow.python.keras.callbacks import ModelCheckpoint
import datetime
date = datetime.datetime.now()
data_str = date.strftime("%m%d_%H%M")

path = './_save/keras36_cnn/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k36_', data_str, '_', filename])

mcp = ModelCheckpoint(monitor = 'val_loss', mode = 'auto',verbose = 1, save_best_only=True, filepath = myFilepath)

###################### 훈련 ############################

start = time.time()
hist = model.fit(x_train, y_train,
                epochs=myEpochs,
                batch_size=myBatch,
                verbose=2,
                validation_split=0.2,
                callbacks=[es, mcp],
                )

end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

###################### 평가, 예측 ############################
results = model.evaluate(x_test, y_test)
y_predict = (model.predict(x_test))
# y_test와 y_predict를 argmax를 사용하여 최종 예측 클래스로 변환합니다.
y_test_arg = np.argmax(y_test.values, axis=1) # y_test가 pandas DataFrame이므로 .values로 numpy 배열로 변환
y_predict_arg = np.argmax(y_predict, axis=1)

print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 8)}")
print(f"y_test의 argmax 결과 (첫 10개) : {y_test_arg[:10]}")
print(f"y_predict의 argmax 결과 (첫 10개) : {y_predict_arg[:10]}")

# patience : 100, myBatch_size : 128, loss : 0.04877582564949989, acc : 0.98750001
# y_test의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 5 9]
# y_predict의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 5 9]

# scaler 255
# patience : 100, myBatch_size : 128, loss : 0.042563337832689285, acc : 0.98879999
# y_test의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 5 9]
# y_predict의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 6 9]

# scaler 127.5
# patience : 100, myBatch_size : 128, loss : 0.039490025490522385, acc : 0.98949999
# y_test의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 5 9]
# y_predict의 argmax 결과 (첫 10개) : [7 2 1 0 4 1 4 9 5 9]

# patience : 100, myBatch_size : 128, loss : 0.036940980702638626, acc : 0.98930001

