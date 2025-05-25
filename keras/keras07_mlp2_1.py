import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. data
x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9],
              [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = np.transpose(x) # (3, 10) -> (10, 3)

# 2. model struct
model = Sequential()
model.add(Dense(10, input_dim = 3))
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
results = model.predict([[11, 2.0, -1]])
print('loss : ', loss)
print('예측값 : ', results)

# loss :  5.503153271621541e-13
# 예측값 :  [[11.000001]]
