import numpy as np
import pandas as pd

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D

import time

from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler


model = Sequential()
model.add(Conv2D(filters = 10, kernel_size = (2, 2),
                 strides = 1,
                 padding = 'same',
                 input_shape = (10, 10, 1)
                 ))
model.add(Conv2D(filters = 10, kernel_size = (2, 2),
                 strides = 1,
                #  padding = 'valid'
                 ))
model.add(Conv2D(filters = 9, kernel_size = (3, 3),
                 strides = 1,
                 padding = 'valid'
                 ))
model.add(Conv2D(18, 4))

model.summary()
