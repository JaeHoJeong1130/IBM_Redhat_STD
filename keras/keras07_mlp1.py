import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. data
x = np.array([[1, 2, 3, 4, 5],
              [6, 7, 8, 9, 10]])
y = np.array([1, 2, 3, 4, 5])
print(x.shape)  # (2, 5)
print(y.shape)  # (5,)
# 원데이터가 열이 맞지 않아서, 바꿔줘야 한다
# x = np.array([[1, 6], [2, 7], [3, 8], [4, 9], [5, 10]])

x = np.transpose(x) # (2, 5) -> (5, 2)
print(x.shape)  # (5, 2)

# 2. model struct
model = Sequential()
model.add(Dense(10, input_dim = 2))
model.add(Dense(10))
model.add(Dense(10))
model.add(Dense(10))
model.add(Dense(10))
model.add(Dense(1))

# 3. compile, training
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 100, batch_size = 1)

# 4. eval, pred
loss = model.evaluate(x, y)
results = model.predict([[6, 11]])    # (1, 2)
print('loss : ', loss)
print('[6, 11]의 예측값 : ', results)

# loss :  6.593836804694164e-13
# [6, 11]의 예측값 :  [[6.]]
