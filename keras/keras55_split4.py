import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, GRU
from tensorflow.keras.callbacks import EarlyStopping

a = np.array(range(1, 101))
x_predict = np.array(range(96, 106))

# 106 예측

timesteps = 11
# print(a)

# x.shape = n, 5, 1

def split_data(dataset, size):
    list = []
    for i in range(len(dataset) - size + 1):
        subset = dataset[i : (i + size)]
        list.append(subset)
    
    return np.array(list)

b = split_data(a, timesteps) # 트레인 x, y 데이터
x_predict = split_data(x_predict, 10) # 테스트 x 데이터
# print(b)
# print(b.shape) # (90, 11)

x = b[:, :-1]
y = b[:, -1]

# print(x)
# print(y)
# print(x.shape, y.shape) # (90, 10) (90,)
# print(p)

x = x.reshape(-1, 5, 2)
x_predict = x_predict.reshape(-1, 5, 2)

# print(x.shape) # (95, 5, 1)
# print(x_predict.shape) # (6, 5, 1)

# 2. 모델 구성
model = Sequential()
model.add(SimpleRNN(10, input_shape = (5, 2), activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(1))

# 3. 컴파일 훈련
model.compile(loss = 'mse', optimizer = 'adam')

model.fit(x, y, epochs = 1000)

results = model.evaluate(x, y)
print('loss : ', results)

y_pred = model.predict(x_predict)

print('pred : ', y_pred)

# loss :  1.6696107195457444e-05
# pred :  [[105.99981]]
