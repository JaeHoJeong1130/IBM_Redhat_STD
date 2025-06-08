from sklearn.datasets import fetch_covtype

import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

datasets = fetch_covtype()

x = datasets.data
y = datasets.target

# print(x.shape)#(581012, 54)
# print(y.shape)#(581012,)
# print(np.unique(y, return_counts=True))
# (array([1, 2, 3, 4, 5, 6, 7]), array([211840, 283301,  35754,   2747,   9493,  17367,  20510],
#       dtype=int64))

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
model.add(Dense(7, activation='softmax'))


model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

es = EarlyStopping(monitor = 'val_loss', mode = 'min', patience = myPatience,
                   restore_best_weights = True,
                   )

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2, validation_split = 0.1, callbacks = [es],
                 )

results = model.evaluate(x_test, y_test)
y_predict = np.round(model.predict(x_test))
accScore = accuracy_score(y_test, y_predict)

print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, MaxAcc : {MaxAccScore}")

# # print(hist.history['loss'])
# plt.figure(figsize=(10, 5))
# plt.plot(hist.history['loss'], c='red', label = 'loss') # y값만 넣으면 시간 순으로 그림 그림
# plt.plot(hist.history['val_loss'], c='blue', label = 'val_loss')
# plt.title('갑상선 Loss')
# plt.xlabel('epochs')
# plt.ylabel('loss')
# plt.legend(loc = 'upper right') # 우측 상단에 label 표시
# plt.grid()  # 격자표시
# plt.show()
