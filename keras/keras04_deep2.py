from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# data
x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([1, 2, 3, 5, 4, 6])

# model struct
model = Sequential()
model.add(Dense(32, input_dim = 1))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

# compile, training
myEpochs = 100
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = myEpochs)

# eval, pred
loss = model.evaluate(x, y)
result = model.predict([7])
print('epochs : ', myEpochs)
print('loss : ', loss)
print('result : ', result)

# epochs :  100
# loss :  0.323811799287796
# result :  [[6.8026247]]
