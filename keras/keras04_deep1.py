from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

# 1. 데이터
x = np.array([1, 2, 3, 4, 5])
y = np.array([1, 2, 3, 4, 5])

# 2. 모델 구성
model = Sequential()
model.add(Dense(4, input_dim = 1))
model.add(Dense(8, input_dim = 4))
model.add(Dense(12, input_dim = 8))
model.add(Dense(16, input_dim = 12))
model.add(Dense(12, input_dim = 16))
model.add(Dense(8, input_dim = 12))
model.add(Dense(4, input_dim = 8))
model.add(Dense(1, input_dim = 4))

# 3. 컴파일, 훈련
myEpochs = 300
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = myEpochs)

# 4. 평가, 예측
loss = model.evaluate(x, y)
print('######################################')
print('epoch : ', myEpochs)
print('loss : ', loss)
results = model.predict([6])
print('6의 예측 값 : ', results)
