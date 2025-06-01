import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 1. data
x = np.array(range(0, 17))
y = np.array(range(0, 17))

x_train = x[:10]
y_train = y[:10]

x_valid = x[10:14]
y_valid = y[10:14]

x_test = x[14:]
y_test = y[14:17]

model = Sequential()
model.add(Dense(10, input_dim = 1, activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(10, activation='relu'))
model.add(Dense(1, activation='relu'))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 1000, batch_size = 1,
          verbose = 1, validation_data = (x_valid, y_valid))

loss = model.evaluate(x_test, y_test)
result = model.predict([18])

print(loss, result)
