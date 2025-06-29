from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten

#원본은 (N, 5, 5, 1) 이미지
# 세로, 가로, 색깔
# height, width, channels
model = Sequential()
model.add(Conv2D(filters = 10, kernel_size = (2, 2), input_shape = (5, 5, 1))) # 4, 4, 10 이 된다
model.add(Conv2D(5, (2, 2)))
model.add(Flatten())
model.add(Dense(units = 10))
model.add(Dense(3))


model.summary()
