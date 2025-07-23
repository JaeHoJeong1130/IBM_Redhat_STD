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
              [8, 9, 10],
              [9, 10, 11],
              [10, 11, 12],
              [20, 30, 40],
              [30, 40, 50],
              [40, 50, 60]
              ])

y = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 50, 60, 70])

x = x.reshape(x.shape[0], x.shape[1], 1)


# 2. 모델 구성
model = Sequential()
model.add(Conv1D(filters = 10, kernel_size = 2, 
                 padding = 'same', input_shape = (3, 1),
                 activation='relu'))   # (None, 3, 10)
model.add(Conv1D(9, 2, activation='relu'))                  # (None, 2, 9)
model.add(Flatten())                                        # (None, 18) 
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(1))

# 3. 컴파일 훈련
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 1000)

results = model.evaluate(x, y)
print('loss : ', results)

x_pred = np.array([50, 60, 70]).reshape(1, 3, 1)
y_pred = model.predict(x_pred)

print('pred : ', y_pred)

# loss :  6.092922831157921e-06
# pred :  [[79.99869]]


# loss :  0.0014938358217477798
# pred :  [[79.83394]]
