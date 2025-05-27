import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 7, 5, 7, 8, 6, 10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.3,
    random_state = 456
)

model = Sequential()
model.add(Dense(32, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 100, batch_size = 7)

loss = model.evaluate(x_test, y_test)
result = model.predict([x])
print('loss : ', loss)
print('result : ', result)

import matplotlib.pyplot as plt
plt.scatter(x, y)   # 데이터 점찍기
plt.plot(x, result, color = 'red')
plt.show()

# loss :  0.028581537306308746
# result :  [[1.25151  ]
#  [2.144957 ]
#  [3.038403 ]
#  [3.9318504]
#  [4.8252964]
#  [5.718743 ]
#  [6.6121883]
#  [7.5056357]
#  [8.399081 ]
#  [9.292526 ]]
