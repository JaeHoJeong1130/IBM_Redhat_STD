import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split


x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
y = np.array([1, 2, 4, 3, 5, 7, 9, 3, 8, 12, 13,  8, 14, 15,  9,  6, 17, 23, 21, 20])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.3,
    random_state = 456
)

model = Sequential()
model.add(Dense(16, input_dim = 1))
model.add(Dense(64))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 1000, batch_size = 20)

loss = model.evaluate(x_test, y_test)
result = model.predict(([x]))

print('loss : ', loss)
print('result : ', result)

plt.scatter(x, y)
plt.plot(x, result, color = 'red')
plt.show()

# loss :  5.22158145904541
# result :  [[-0.10965133]
#  [ 0.887121  ]
#  [ 1.8838927 ]
#  [ 2.880665  ]
#  [ 3.877438  ]
#  [ 4.8742094 ]
#  [ 5.8709807 ]
#  [ 6.867755  ]
#  [ 7.864525  ]
#  [ 8.861299  ]
#  [ 9.858069  ]
#  [10.854841  ]
#  [11.851615  ]
#  [12.848388  ]
#  [13.845159  ]
#  [14.84193   ]
#  [15.838702  ]
#  [16.835478  ]
#  [17.83225   ]
#  [18.829018  ]]
