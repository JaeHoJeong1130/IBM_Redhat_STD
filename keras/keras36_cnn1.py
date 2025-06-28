from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D

#원본은 (N, 5, 5, 1) 이미지
model = Sequential()
model.add(Conv2D(10, (2, 2), input_shape = (5, 5, 1))) # 4, 4, 10 이 된다
model.add(Conv2D(5, (2, 2)))

model.summary()
