import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D

# 100, 100, 3 -> 10, 10, 11으로 만들기

model = Sequential()
model.add(Conv2D(filters = 11, 
                 kernel_size = (2, 2),
                 padding = 'same',
                 input_shape = (100, 100, 3)))
model.add(MaxPooling2D())
model.add(Conv2D(filters = 11, 
                 kernel_size = (2, 2),
                 padding = 'same'
                 ))
model.add(MaxPooling2D())
model.add(Conv2D(filters = 11, 
                 kernel_size = (2, 2),
                 padding = 'valid'
                 ))
model.add(MaxPooling2D())
model.add(Conv2D(filters = 11, 
                 kernel_size = (3, 3),
                 padding = 'valid'
                 ))

model.summary()
