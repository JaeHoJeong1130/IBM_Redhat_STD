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
optim = [Adam, AdaGrad, SGD, RMSProp]
learning_rate = [0.1, 0.01, 0.05, 0.001, 0.0001]

for op in optim:
    for lr in learning_rate:

        # 2. 모델구성 // 맹그러바
        model = Sequential()
        model.add(Dense(128, input_dim = 8))
        model.add(Dense(64, activation = 'relu'))
        model.add(Dense(32, activation = 'relu'))
        model.add(Dense(16, activation = 'relu'))
        model.add(Dense(1))

        # 3. 컴파일, 훈련

        model.compile(loss = 'mse', optimizer = optim(learning_rate=lr))

        start = time.time()

        hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                        verbose = 0,
                        validation_split = 0.2,
                        )
        
        results = model.evaluate(x_test, y_test)
        print('optimizer :', op, ' learning rate :', lr)
        print('loss :', results)
        
        # 최고 성능 모델 정보 업데이트
        if loss < best_loss:
            best_loss = loss
            best_optimizer = op.__name__
            best_lr = lr

print("="*30)
print(f"Best Optimizer: {best_optimizer}")
print(f"Best Learning Rate: {best_lr}")
print(f"Best Loss (MSE): {best_loss:.4f}")
print("="*30)

