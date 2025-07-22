import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, SimpleRNN, LSTM, GRU, Bidirectional

datasets = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = np.array([[1, 2, 3],
              [2, 3, 4],
              [3, 4, 5],
              [4, 5, 6],
              [5, 6, 7],
              [6, 7, 8],
              [7, 8, 9],
              ])

y = np.array([4, 5, 6, 7, 8, 9, 10])

print(x.shape, y.shape)

x = x.reshape(x.shape[0], x.shape[1], 1)

# model = Sequential()
# model.add(LSTM(units = 10, input_shape = (3, 1)))
# model.add(Dense(7))
# model.add(Dense(1))

# model = Sequential()
# model.add(Bidirectional(LSTM(units = 10), input_shape = (3, 1)))
# model.add(Dense(7))
# model.add(Dense(1))

# model = Sequential()
# model.add(Bidirectional(GRU(units = 10), input_shape = (3, 1)))
# model.add(Dense(7))
# model.add(Dense(1))

model = Sequential()
model.add(Bidirectional(SimpleRNN(units = 10), input_shape = (3, 1)))
model.add(Dense(7))
model.add(Dense(1))

model.summary()
# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  lstm (LSTM)                 (None, 10)                480

#  dense (Dense)               (None, 7)                 77

#  dense_1 (Dense)             (None, 1)                 8

# =================================================================
# Total params: 565
# Trainable params: 565
# Non-trainable params: 0
# _________________________________________________________________

# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  bidirectional (Bidirectiona  (None, 20)               960
#  l)

#  dense (Dense)               (None, 7)                 147

#  dense_1 (Dense)             (None, 1)                 8

# =================================================================
# Total params: 1,115
# Trainable params: 1,115
# Non-trainable params: 0
# _________________________________________________________________

# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  bidirectional (Bidirectiona  (None, 20)               780
#  l)

#  dense (Dense)               (None, 7)                 147

#  dense_1 (Dense)             (None, 1)                 8

# =================================================================
# Total params: 935
# Trainable params: 935
# Non-trainable params: 0
# _________________________________________________________________

# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  bidirectional (Bidirectiona  (None, 20)               240
#  l)

#  dense (Dense)               (None, 7)                 147

#  dense_1 (Dense)             (None, 1)                 8

# =================================================================
# Total params: 395
# Trainable params: 395
# Non-trainable params: 0
# _________________________________________________________________
