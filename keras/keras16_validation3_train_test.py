# 16-2 copy

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 1. data
x = np.array(range(0, 17))
y = np.array(range(0, 17))

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    random_state=13,
    test_size = 0.15
)

x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train,
    random_state=13,
    test_size = 0.2
)

print(x)
print(x_train)
print(x_valid)
print(x_test)


exit()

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
