import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


x = np.array([range(10), range(21, 31), range(201, 211)])
x = x.T # (10, 3)

y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]])
y = y.T

exit()
#[실습]
# [[10, 31, 211], [11, 32, 212]] 예측

model = Sequential()
model.add(Dense(16, input_dim = 3))
model.add(Dense(32))
model.add(Dense(16))
model.add(Dense(2))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x, y, epochs = 5000, batch_size = 6)

loss = model.evaluate(x, y)
result = model.predict([[10, 31, 211], [11, 32, 212]])

print("loss : ", loss)
print("result : ", result)

# loss :  0.002363043837249279
# result :  [[10.966693    0.02489762]
#           [11.958345   -0.981553  ]]
