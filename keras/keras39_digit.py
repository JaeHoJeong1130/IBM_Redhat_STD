from sklearn.datasets import load_digits

import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

import matplotlib.pyplot as plt

datasets = load_digits()

x = datasets.data
y = datasets.target

print(x.shape)#(1797, 64)
print(y.shape)#(1797,)
# print(np.unique(y, return_counts=True))

x = x.reshape(1797, 8, 8)

aaa = 9

fig, (ax1) = plt.subplots(1, figsize=(10, 5))

ax1.imshow(x[aaa], 'gray')

plt.show()

y_keras = pd.get_dummies(y)
###################### 변수 선언 ############################
num = 0.5
myRand = 123
maxRand = 0
myDim = x.shape[1]
myEpochs = 999999
myBatch = 2048
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 30
count = 0

x_train, x_test, y_train, y_test = train_test_split(
    x, y_keras, test_size=0.1, random_state=45, shuffle=True,
    # stratify=y,
)

exit()
from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

model = Sequential()
model.add(Dense(128, input_dim=myDim))
model.add(BatchNormalization())
model.add(Dense(64, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(32, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(16, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(10, activation='softmax'))


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

es = EarlyStopping(monitor = 'val_loss', mode = 'min', patience = myPatience,
                   restore_best_weights = True,
                   )

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2, validation_split = 0.1, callbacks = [es],
                 )

######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

results = model.evaluate(x_test, y_test)
y_predict = np.round(model.predict(x_test))
accScore = accuracy_score(y_test, y_predict)

print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, MaxAcc : {MaxAccScore}")

# patience : 30, myBatch_size : 2048, loss : 0.07181207090616226, acc : 0.9611, MaxAcc : 0
