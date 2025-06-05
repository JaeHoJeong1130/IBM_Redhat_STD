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

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es])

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

# 걸린 시간 :  31.25 초
# 6/6 [==============================] - 0s 787us/step - loss: 0.0482 - acc: 0.9883
# 6/6 [==============================] - 0s 3ms/step
# loss :  0.0482114776968956
# acc :  0.9883
# accScore :  0.9883040935672515

