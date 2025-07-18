import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, GRU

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

x = x.reshape(x.shape[0], x.shape[1], 1)

print(x.shape) # (7, 3, 1) (batch_size, timestep, feature)
# [[[1],[2],[3]],
#  [[2],[3],[4]],
#  [[3],[4],[5]],
#  [[4],[5],[6]],
#  [[5],[6],[7]],
#  [[6],[7],[8]],
#  [[7],[8],[9]]]

# 2. 모델 구성
model = Sequential()
# model.add(SimpleRNN(5, input_shape = (3, 1)))
# model.add(LSTM(units = 10, input_shape = (3, 1)))
model.add(GRU(units = 10, input_shape = (3, 1)))
model.add(Dense(5, activation='relu'))
model.add(Dense(1))

model.summary()
# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  simple_rnn (SimpleRNN)      (None, 10)                120

#  dense (Dense)               (None, 5)                 55

#  dense_1 (Dense)             (None, 1)                 6

# =================================================================
# Total params: 181
# Trainable params: 181
# Non-trainable params: 0

# simple_rnn 파라미터 개수 = feature * units + units * units + bias * units
# _________________________________________________________________


# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  lstm (LSTM)                 (None, 10)                480

#  dense (Dense)               (None, 5)                 55

#  dense_1 (Dense)             (None, 1)                 6

# =================================================================
# Total params: 541
# Trainable params: 541
# Non-trainable params: 0
# _________________________________________________________________


# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  gru (GRU)                   (None, 10)                390

#  dense (Dense)               (None, 5)                 55

#  dense_1 (Dense)             (None, 1)                 6

# =================================================================
# Total params: 451
# Trainable params: 451
# Non-trainable params: 0
# _________________________________________________________________
exit()
