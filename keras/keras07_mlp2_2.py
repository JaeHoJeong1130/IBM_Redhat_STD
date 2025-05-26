import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

#1. data
x = np.array(range(10)) # [0 1 2 3 4 5 6 7 8 9] shape = (10, )
x = np.array(range(1, 10))  # [1 2 3 4 5 6 7 8 9]
x = np.array(range(1, 11))  # [1 2 3 4 5 6 7 8 9 10]

x = np.array([range(10), range(21, 31), range(201, 211)])
# [[  0   1   2   3   4   5   6   7   8   9]    shape = (3, 10)
#  [ 21  22  23  24  25  26  27  28  29  30]
#  [201 202 203 204 205 206 207 208 209 210]]   두개 이상은 리스트

x = x.T # T = transpose : 전치행렬

y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

#[실습]
# [10, 31, 211] 예측

model = Sequential()
model.add(Dense(32, input_dim = 3))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 1000, batch_size = 1)

loss = model.evaluate(x, y)
result = model.predict([[10, 31, 211]])

print('loss : ', loss)
print('result : ', result)

# loss :  0.0007773711113259196
# result :  [[10.957595]]
