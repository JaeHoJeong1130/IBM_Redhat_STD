import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split

# 1
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# [실습] 넘파이 리스트의 슬라이싱

x_train, x_test, y_train, y_test = train_test_split(x, y, 
                                                    test_size=0.3, 
                                                    shuffle = True,
                                                    random_state=77
                                                    )

print(x_train, x_test)
print(y_train, y_test)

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
model.fit(x_train, y_train, epochs = 3000, batch_size = 7)

# 4
loss = model.evaluate(x_test, y_test)
result = model.predict([11])
print('loss : ', loss)
print('result : ', result)

# loss :  3.22112697842894e-13
# result :  [[11.000002]]
