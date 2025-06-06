import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import r2_score, mean_squared_error

###################### 변수 선언 ############################
num = 0.8
myRand = 55
maxRand = 0
myEpochs = 777777
myBatch = 8
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 50
count = 0

# 1. data
datasets = load_iris()

x = datasets.data
y = datasets.target
# print(x.shape, y.shape)
# (150, 4) (150,)

# print(np.unique(y, return_counts=True))
# (array([0, 1, 2]), array([50, 50, 50], dtype=int64))

################### OneHotEncoding #########################
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.utils import to_categorical

y = y.reshape(-1, 1)
ohe = OneHotEncoder()
y = ohe.fit_transform(y)
print(y)
print(y.shape)
print(type(y))
y = y.toarray()
print(y.shape)
print(type(y))

exit()
# 1) sklearn OneHotEncoder 사용
onehot = OneHotEncoder(sparse=False)  # sparse=False는 numpy 배열 반환
y_sk = onehot.fit_transform(y.reshape(-1, 1)) # 데이터 전체를 표현할때 -1이라고함, 여기선 자동으로 계산해주란뜻

# 2) pandas get_dummies 사용 (dataframe)
y_pd = pd.get_dummies(y)

# 3) keras to_categorical 사용
y_keras = to_categorical(y)


# 2.
x_train, x_test, y_train, y_test = train_test_split(
    x, y_keras, test_size=0.1, random_state=55, 
)

model = Sequential()
model.add(Dense(128, input_dim = 4))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(3, activation = 'softmax'))

# 3.
model.compile(loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['acc'])

es = EarlyStopping(monitor = 'val_loss',
                   mode = 'min',
                   patience = myPatience,
                   restore_best_weights = True,
                   )

model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
          verbose = 1, validation_split = 0.1,
          callbacks=[es])

# 4.
loss = model.evaluate(x_test, y_test)
pred = model.predict([x_test])
print(f"myEpochs : {myEpochs}, patience : {myPatience}, myBatch_size : {myBatch}, loss : {loss[0]}, acc : {round(loss[1], 4)}, MaxAcc : {MaxAccScore}")
print('rand_state : ', myRand)

print(pred)

# myEpochs : 777777, patience : 50, myBatch_size : 8, loss : 0.006888356525450945, acc : 1.0, MaxAcc : 0
# rand_state :  55
# [[1.00000000e+00 6.83148693e-09 1.03172047e-10]
#  [1.00000000e+00 9.45175743e-11 1.67834561e-12]
#  [1.00000000e+00 3.65098849e-08 9.19551879e-10]
#  [5.19546302e-05 1.92222539e-02 9.80725825e-01]
#  [7.84799067e-06 9.59882047e-04 9.99032259e-01]
#  [1.00000000e+00 6.08120976e-09 1.05392306e-10]
#  [3.67969255e-06 7.47868791e-04 9.99248445e-01]
#  [1.11986708e-04 2.26753410e-02 9.77212727e-01]
#  [1.00000000e+00 4.86563307e-12 1.79420050e-13]
#  [1.00000000e+00 5.52448032e-10 1.09997497e-11]
#  [1.00000000e+00 8.97143471e-12 8.22387460e-13]
#  [7.03227532e-04 9.43557978e-01 5.57387955e-02]
#  [1.44306011e-06 2.27291705e-04 9.99771297e-01]
#  [1.00000000e+00 1.78583353e-08 2.39459313e-10]
#  [3.25258111e-06 7.62281648e-04 9.99234438e-01]]
