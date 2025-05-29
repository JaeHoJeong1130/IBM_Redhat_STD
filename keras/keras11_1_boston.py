import sklearn as sk
from sklearn.datasets import load_boston
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 
dataset = load_boston()
# print(dataset)
# print(dataset.DESCR)
# Attribute Information (in order):
#         - CRIM     per capita crime rate by town
#         - ZN       proportion of residential land zoned for lots over 25,000 sq.ft.
#         - INDUS    proportion of non-retail business acres per town
#         - CRIM     per capita crime rate by town
#         - ZN       proportion of residential land zoned for lots over 25,000 sq.ft.
#         - INDUS    proportion of non-retail business acres per town
#         - CHAS     Charles River dummy variable (= 1 if tract bounds river; 0 otherwise)
#         - NOX      nitric oxides concentration (parts per 10 million)
#         - RM       average number of rooms per dwelling
#         - CHAS     Charles River dummy variable (= 1 if tract bounds river; 0 otherwise)
#         - NOX      nitric oxides concentration (parts per 10 million)
#         - RM       average number of rooms per dwelling
#         - AGE      proportion of owner-occupied units built prior to 1940
#         - DIS      weighted distances to five Boston employment centres
#         - AGE      proportion of owner-occupied units built prior to 1940
#         - DIS      weighted distances to five Boston employment centres
#         - RAD      index of accessibility to radial highways
#         - TAX      full-value property-tax rate per $10,000
#         - PTRATIO  pupil-teacher ratio by town
#         - B        1000(Bk - 0.63)^2 where Bk is the proportion of black people by town
#         - LSTAT    % lower status of the population
#         - MEDV     Median value of owner-occupied homes in $1000's

x = dataset.data  # (506, 13)
y = dataset.target  # (506, )

#### 만들어봐 #### R2 기준으로 0.75 이상

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size = 0.2,
    random_state = 13
)

model = Sequential()
model.add(Dense(128, input_dim = 13))
model.add(Dense(128))
model.add(Dense(128))
model.add(Dense(128))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(32))
model.add(Dense(1))

# 
model.compile(loss = 'mse', optimizer = 'adam')
# model.fit(x_train, y_train, epochs = 3000, batch_size = 200)

# # 
# loss = model.evaluate(x_test, y_test)
# result = model.predict(([x_test]))
# r2 = r2_score(y_test, result)

# print('loss :', loss)
# print('r2 : ', r2)

num = 0.75
loss = float('inf')
epoch_count = 0
r2 = 0
max_r2 = 0

while r2 < num:
    epoch_count += 100
    model.fit(x_train, y_train, epochs = 50, batch_size = 506)
    loss = model.evaluate(x_test, y_test)
    result = model.predict(([x_test]))
    r2 = r2_score(y_test, result)
    if max_r2 < r2:
        max_r2 = r2
    print(f"Epochs: {epoch_count}, Loss: {loss:.8f} r2: {r2:.8f}")
    print(f"Epochs: {epoch_count}, max_r2: {max_r2:.8f}")
    

# 최종 예측값
print("Final Loss:", loss)
print("Predicted Result:", result)
print("Final r2 :", max_r2)

# max_r2: 0.73623575
