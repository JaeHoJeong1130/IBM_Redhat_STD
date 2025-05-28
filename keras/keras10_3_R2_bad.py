# 20250611 보강

"""
R2를 음수가 아닌 0.5이하로
데이터는 건들지 않기
레이어는 인 아웃 포함 7개 이상
배치사이즈 1
히든레이어 노드 10개 이상 100개 이하
train 사이즈 75%
epoch 100번 이상
loss지표는 mse, mae
dropout 금지
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

from sklearn.model_selection import train_test_split


x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
# y = np.array([1, 2, 4, 3, 5, 7, 9, 3, 8, 12, 13,  8, 14, 15,  9,  6, 17, 23, 21, 20])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.25,
    random_state = 456
)

model = Sequential()
model.add(Dense(10, input_dim = 1))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='sigmoid'))
model.add(Dense(10, activation='relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')
model.fit(x_train, y_train, epochs = 100, batch_size = 1)

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))

print('loss : ', loss)
print('result : ', result)

from sklearn.metrics import r2_score, mean_squared_error

# def RMSE(y_test, y_predict):
#     return np.sqrt(mean_squared_error(y_test, y_predict))

# rmse = RMSE(y_test, result)
# print('RMSE : ', rmse)

r2 = r2_score(y_test, result)
print('r2 :', r2)

# loss :  21.67617416381836
# result :  [[7.146204 ]
#  [8.746785 ]
#  [5.2787447]
#  [9.989998 ]
#  [5.2787447]]
# r2 : 0.42957430901228455

# loss :  29.305572509765625
# result :  [[6.719638 ]
#  [7.83018  ]
#  [5.6318016]
#  [8.673521 ]
#  [5.6299376]]
# r2 : 0.22880072398417461


# loss :  35.763389587402344
# result :  [[10.654678]
#  [11.316573]
#  [10.278876]
#  [11.335819]
#  [10.280595]]
# r2 : 0.05885824443476895

# loss :  28.171594619750977
# result :  [[ 9.892863]
#  [12.699772]
#  [ 9.70926 ]
#  [12.723994]
#  [ 9.709729]]
# r2 : 0.25864225287125586
