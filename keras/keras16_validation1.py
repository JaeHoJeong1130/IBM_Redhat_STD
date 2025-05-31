# 8-1 copy

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1  
x_train = np.array([1, 2, 3, 4, 5, 6])
y_train = np.array([1, 2, 3, 4, 5, 6])

x_valid = np.array([7, 8])
y_valid = np.array([7, 8])

x_test = np.array([9, 10])
y_test = np.array([9, 10])

# 2
model = Sequential()
model.add(Dense(128, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(16))
model.add(Dense(1))

# 3 컴파일, 훈련 + 검증
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 3000, batch_size = 1,
          validation_data=(x_valid, y_valid)
          )

# 4
loss = model.evaluate(x_test, y_test)
result = model.predict([11])
print('loss : ', loss)
print('result : ', result)

