import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split


x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
y = np.array([1, 2, 4, 3, 5, 7, 9, 3, 8, 12, 13,  8, 14, 15,  9,  6, 17, 23, 21, 20])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.3,
    random_state = 456
)

model = Sequential()
model.add(Dense(16, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 1000, batch_size = 20)

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))

print('loss : ', loss)
print('result : ', result)

from sklearn.metrics import r2_score, mean_squared_error

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)

# loss :  5.22128438949585
# result :  [[ 8.861351 ]
#  [12.848387 ]
#  [-0.1094837]
#  [15.838667 ]
#  [ 1.8840353]
#  [ 5.8710732]]
# RMSE :  2.2850125781157566

