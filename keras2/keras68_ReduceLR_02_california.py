# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import sklearn as sk
import time
import tensorflow as tf

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score, mean_squared_error

from tensorflow.keras.callbacks import EarlyStopping, ModelChechPoint
from tensorflow.keras.callbacks import ReduceLROnPlateau

# 1. data
datasets = fetch_california_housing()
x = datasets.data   # (20640, 8)
y = datasets.target # (20640, )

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

from tensorflow.keras.optimizers import Adam, Adagrad, SGD, RMSProp

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 8))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

# 3. 컴파일, 훈련

model.compile(loss = 'mse', optimizer = Adam(learning_rate=0.01))

es = EarlyStopping(monitor='val_loss', mode='min',
                    patience=20, verbose=1,
                    restore_best_weights=True,
                    )
rlr = ReduceLROnPlateau(monitor='val_loss', mode='auto',
                        patience=10, verbose=1,
                        factor=0.5, # 러닝레이트 줄이는 비율
                        )


hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                verbose = 0,
                validation_split = 0.2,
                callbacks = [es, rlr]
                )

results = model.evaluate(x_test, y_test)
print('loss :', results)
        
        


