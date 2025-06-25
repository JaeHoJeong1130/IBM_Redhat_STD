import sklearn as sk
import numpy as np
import time
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.datasets import load_boston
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
myEpochs = 200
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
# model.add(Dense(128, input_dim = 13))
model.add(Dense(128, input_shape = (13, )))
model.add(Dropout(0.25))
model.add(Dense(64, activation = 'relu'))
model.add(Dropout(0.25))
model.add(Dense(32, activation = 'relu'))
model.add(Dropout(0.25))
model.add(Dense(16, activation = 'relu'))
model.add(Dropout(0.25))
model.add(Dense(1))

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
# 걸린시간 :  4.89 초

# tf273gpu
# GPU O
# 걸린시간 :  10.26 초


# 12/12 - 0s - loss: 1.6193 - val_loss: 12.3284 - 17ms/epoch - 1ms/step

# 12/12 - 0s - loss: 45.5888 - val_loss: 12.4420 - 25ms/epoch - 2ms/step
