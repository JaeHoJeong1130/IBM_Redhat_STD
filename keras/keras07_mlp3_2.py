import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


x = np.array([range(10), range(21, 31), range(201, 211)])
x = x.T

y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
              [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]])
y = y.T

#[실습]
# [[10, 31, 211], [11, 32, 212]] 예측

model = Sequential()
model.add(Dense(8, input_dim = 3))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(3))


model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 1000, batch_size = 1)

# 1. 배치사이즈 > 데이터 총 숫자 -> 배치 = 데이터 총숫자
# 2. 15개 사이즈로 했을때도 문제였다

loss = model.evaluate(x, y)
result = model.predict([[10, 31, 211], [11, 32, 212]])

print('loss : ', loss)
print('result : ', result)

# loss :  4.726499014395813e-07
# result :  [[ 1.0999733e+01  2.1690195e-03 -1.0005618e+00]
#           [ 1.1999696e+01 -9.9742901e-01 -2.0006781e+00]]
