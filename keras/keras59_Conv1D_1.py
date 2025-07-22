# 52_1 copy

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, GRU, Conv1D, Flatten

datasets = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = np.array([[1, 2, 3],
              [2, 3, 4],
              [3, 4, 5],
              [4, 5, 6],
              [5, 6, 7],
              [6, 7, 8],
              [7, 8, 9],
              ])

y = np.array([4, 5, 6, 7, 8, 9, 10])

x = x.reshape(x.shape[0], x.shape[1], 1)

print(x.shape) # (7, 3, 1) (batch_size, timestep, feature)
# [[[1],[2],[3]],
#  [[2],[3],[4]],
#  [[3],[4],[5]],
#  [[4],[5],[6]],
#  [[5],[6],[7]],
#  [[6],[7],[8]],
#  [[7],[8],[9]]]

# 2. 모델 구성
model = Sequential()
model.add(Conv1D(filters = 10, kernel_size = 2, 
                 padding = 'same', input_shape = (3, 1)))   # (None, 3, 10)
model.add(Conv1D(9, 2))                                     # (None, 2, 9)
model.add(Flatten())                                        # (None, 18) 
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))

# 3. 컴파일 훈련
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 1500)

results = model.evaluate(x, y)
print('loss : ', results)

x_pred = np.array([8, 9, 10]).reshape(1, 3, 1)
y_pred = model.predict(x_pred)

print('pred : ', y_pred)

# RNN [8, 9, 10]
# loss :  6.504511339266994e-12
# pred :  [[11.000006]]

# LSTM
# loss :  6.7056862462777644e-06
# pred :  [[10.808562]]
# input relu
# loss :  0.00011219547741347924
# pred :  [[10.984397]]

# GRU
# loss :  2.941814727819292e-06
# pred :  [[10.706925]]
# input relu
# loss :  0.0002859156229533255
# pred :  [[10.942792]]
