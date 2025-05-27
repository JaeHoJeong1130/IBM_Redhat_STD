import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# [실습] 넘파이 리스트의 슬라이싱

x_train = x[:7]
y_train = y[:7]

x_test = x[7:]
y_test = y[7:]

print(x_train, x_test)
print(y_train, y_test)

# x_train = np.array([1, 2, 3, 4, 5, 6, 7])
# y_train = np.array([1, 2, 3, 4, 5, 6, 7])

# x_test = np.array([8, 9, 10])
# y_test = np.array([8, 9, 10])

# 2
model = Sequential()
model.add(Dense(32, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

# 3
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 3000, batch_size = 7)

# 4
loss = model.evaluate(x_test, y_test)
result = model.predict([11])
print('loss : ', loss)
print('result : ', result)

# loss :  6.063298192519884e-13
# result :  [[11.]]
