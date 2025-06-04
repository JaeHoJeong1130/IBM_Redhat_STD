import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import sklearn as sk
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
myEpochs = 200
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

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 8))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

from tensorflow.keras.callbacks import EarlyStopping
es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = 10,
    restore_best_weights = False,
)

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es])

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)


###################### 그리기 ############################
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'  # 윈도우라면

# print(hist.history['loss'])
plt.figure(figsize=(10, 5))
plt.plot(hist.history['loss'], c='red', label = 'loss') # y값만 넣으면 시간 순으로 그림 그림
plt.plot(hist.history['val_loss'], c='blue', label = 'val_loss')
plt.title('캘리포니아 Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(loc = 'upper right') # 우측 상단에 label 표시
plt.grid()  # 격자표시
plt.show()


# myEpochs : 200, myBatch_size : 64, loss : 0.56623816, r2 : 0.57016352, max_r2 : 0.00000000
# RMSE :  0.7524879762185485
# rand_state :  55

# True
# myEpochs : 200, myBatch_size : 64, loss : 0.48365664, r2 : 0.63285188, max_r2 : 0.00000000
# RMSE :  0.6954542799843901
# rand_state :  55

# False
# myEpochs : 200, myBatch_size : 64, loss : 1.31736338, r2 : -0.00002209, max_r2 : 0.00000000
# RMSE :  1.1477643430462063
# rand_state :  55
