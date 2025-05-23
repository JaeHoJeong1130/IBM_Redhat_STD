import tensorflow as tf
# print(tf.__version__)   # 2.9.3
import numpy as np
# print(np.__version__)   # 1.21.1

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. 데이터
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# 2. 모델 구성
model = Sequential()
model.add(Dense(1, input_dim = 1))

# 3. 컴파일, 훈련
model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 8500)

# 4. 평가, 예측
a = 11
result = model.predict(np.array([a]))
print(a, '의 예측값 : ', result)

