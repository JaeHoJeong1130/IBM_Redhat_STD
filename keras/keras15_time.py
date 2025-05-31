# 14 copy

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import time    

x_train = np.array(range(100))
# print(x_train)
# print(x_train.shape)
# x_train = np.array([range(100)])
# print(x_train)
# print(x_train.shape)
# x_train = np.array([range(100)]).T
# print(x_train)
# print(x_train.shape)
y_train = np.array(range(100))

# exit()
# 2
model = Sequential()
model.add(Dense(32, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

# 3
model.compile(loss = 'mse', optimizer = 'adam')

start_time = time.time()    # 현재 시간을 반환, 시작 시간
model.fit(x_train, y_train, epochs = 1000, batch_size = 1, verbose = 0)
end_time = time.time()
t0 = end_time - start_time

start_time = time.time()    # 현재 시간을 반환, 시작 시간
model.fit(x_train, y_train, epochs = 1000, batch_size = 1, verbose = 1)
end_time = time.time()
t1 = end_time - start_time

start_time = time.time()    # 현재 시간을 반환, 시작 시간
model.fit(x_train, y_train, epochs = 1000, batch_size = 1, verbose = 2)
end_time = time.time()
t2 = end_time - start_time

start_time = time.time()    # 현재 시간을 반환, 시작 시간
model.fit(x_train, y_train, epochs = 1000, batch_size = 1, verbose = 3)
end_time = time.time()
t3 = end_time - start_time

# 1000에포 1배치사이즈 버보스 0 1 2 3 비교
print(t0)
print(t1)
print(t2)
print(t3)

# 40.92967224121094
# 52.467307806015015
# 41.98631143569946
# 42.3985641002655


# start_time = time.time()    # 현재 시간을 반환, 시작 시간
# model.fit(x_train, y_train, epochs = 1000, batch_size = 1, verbose = 1)
# end_time = time.time()
# t0 = end_time - start_time

# start_time = time.time()    # 현재 시간을 반환, 시작 시간
# model.fit(x_train, y_train, epochs = 1000, batch_size = 32, verbose = 1)
# end_time = time.time()
# t1 = end_time - start_time

# start_time = time.time()    # 현재 시간을 반환, 시작 시간
# model.fit(x_train, y_train, epochs = 1000, batch_size = 128, verbose = 1)
# end_time = time.time()
# t2 = end_time - start_time

# # 1000에포 1 32 128배치 버보스 1 비교
# print(t0)
# print(t1)
# print(t2)

# 53.02905559539795
# 4.488903760910034
# 1.684175729751587
