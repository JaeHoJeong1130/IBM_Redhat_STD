import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

x = np.array([range(10)])
y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
             [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
             [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]])

print(x)
print(y.shape)  # (3, 10)

x = x.T
y = y.T

model = Sequential()
model.add(Dense(10, input_dim = 1))
model.add(Dense(10))
model.add(Dense(10))
model.add(Dense(3))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 1000, batch_size = 5)

loss = model.evaluate(x, y)
result = model.predict([10])
print('loss : ', loss)
print('result : ', result)

# loss :  1.6520120774826674e-12
# result :  [[12.000001  -1.0000001 -1.9999976]]
