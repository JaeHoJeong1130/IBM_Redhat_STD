from tensorflow.keras.datasets import reuters

import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation, Conv1D, MaxPooling1D, Flatten, LSTM
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

###################### 변수 선언 ############################
num = 0.5
myRand = 334
maxRand = 0
myEpochs = 999999
myBatch = 8982
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 30
lrPatience = 250
count = 0

################################## data #######################################
(x_train, y_train), (x_test, y_test) = reuters.load_data(
    num_words=1000, # 단어사전의 개수, 빈도수가 높은 단어 순으로 1000개
    test_split=0.2,
    # maxlen=200, # 최대 단어의 길이가 100개까지 있는 문장
)

x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, train_size=0.9, random_state=myRand,
    # stratify=y_train
)

# print("뉴스 기사의 최대 길이 : ", max(len(i) for i in x_train)) # 2376
# print("뉴스 기사의 최소 길이 : ", min(len(i) for i in x_train)) # 13
# print("뉴스 기사의 평균 길이 : ", sum(map(len, x_train)) / len(x_train)) # 145.53

# print("뉴스 기사의 최대 길이 : ", max(len(i) for i in x_test)) # 1032
# print("뉴스 기사의 최소 길이 : ", min(len(i) for i in x_test)) # 2
# print("뉴스 기사의 평균 길이 : ", sum(map(len, x_test)) / len(x_test)) # 147.66

# print(x_train)
# print(x_train.shape, y_train.shape) # (8982,) (8982,)
# print(x_test.shape, y_test.shape) # (2246,) (2246,)
# print(y_train)
# [ 3  4  3 ... 25  3 25]
# print(np.unique(y_train))
# [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
#  24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45]

# y_train과 y_test를 원-핫 인코딩으로 변환
y_train = to_categorical(y_train)
y_valid = to_categorical(y_valid)
y_test = to_categorical(y_test)

################################## 패딩 #######################################
from tensorflow.keras.preprocessing.sequence import pad_sequences
x_train = pad_sequences(x_train,
                padding = 'pre',    # 'post' default pre
                maxlen = 2246,
                truncating = 'pre', # 'post' default pre
                )

x_vlaid = pad_sequences(x_valid,
                padding = 'pre',    # 'post' default pre
                maxlen = 2246,
                truncating = 'pre', # 'post' default pre
                )

x_test = pad_sequences(x_test,
                padding = 'pre',    # 'post' default pre
                maxlen = 1032,
                truncating = 'pre', # 'post' default pre
                )

# print(padding_data_train.shape) # (8982, 1000)
# print(padding_data_train)
# [[  0   0   0 ...  15  17  12]
#  [  0   0   0 ... 505  17  12]
#  [  0   0   0 ...  11  17  12]
#  ...
#  [  0   0   0 ... 407  17  12]
#  [  0   0   0 ... 364  17  12]
#  [  0   0   0 ... 113  17  12]]
# print(padding_data_test.shape) # (2246, 1000)
# print(padding_data_test)
# [[  0   0   0 ... 510  17  12]
#  [  0   0   0 ... 760  17  12]
#  [  0   0   0 ...   8  17  12]
#  ...
#  [  0   0   0 ...  11  17  12]
#  [  0   0   0 ...   8  17  12]
#  [  0   0   0 ...   2  17  12]]

# x_train = pd.get_dummies(padding_data_train.reshape(8982 * 1000))
# # print(x_train.shape) # (8982000, 999)
# x_train = np.array(x_train)
# x_train = x_train.reshape(8982, 999, -1)

############################## 4. Scaler 적용 ###################################
# # scaler = MinMaxScaler()
# # scaler = StandardScaler()
# # scaler = MaxAbsScaler()
# scaler = RobustScaler()
# # SMOTE 적용된 최종 학습 데이터로 fit 및 transform
# x_train = scaler.fit_transform(x_train)
# # 검증 데이터와 테스트 데이터에는 transform만 적용
# x_valid = scaler.transform(x_valid)

############################### 5. Model ################################
from tensorflow.keras.layers import Embedding

model = Sequential()
model.add(Embedding(1000, 16))
model.add(LSTM(10, activation='relu'))
model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(46, activation='softmax'))


model.compile(loss='categorical_crossentropy',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=['acc']
            )


es1 = EarlyStopping(monitor='val_loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_f1_score', factor=0.5, patience=lrPatience, verbose=1)

hist = model.fit(x_train, y_train,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 validation_data=(x_valid, y_valid),
                 callbacks=[es1],
                )

######################### 평가, 예측 ####################################
results = model.evaluate(x_test, y_test)

print('loss : ', results[0])
print('acc : ', results[1])

