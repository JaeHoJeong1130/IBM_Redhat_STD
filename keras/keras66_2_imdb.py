from tensorflow.keras.datasets import imdb

import time
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation, Conv1D, MaxPooling1D, Flatten, LSTM, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

###################### 변수 선언 ############################
num = 0.5
myRand = 334
maxRand = 0
myEpochs = 30
myBatch = 2500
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
(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=25000, # 단어사전의 개수, 빈도수가 높은 단어 순으로 1000개
    # maxlen=200, # 최대 단어의 길이가 100개까지 있는 문장
)

# print(x_train)
# print(y_train)
# print(x_train.shape, y_train.shape) # (25000,) (25000,)
# print(x_test.shape, y_test.shape) # (25000,) (25000,)

# x_train, x_valid, y_train, y_valid = train_test_split(
#     x_train, y_train, train_size=0.9, random_state=myRand,
#     # stratify=y_train
# )

# print("뉴스 기사의 최대 길이 : ", max(len(i) for i in x_train)) # 2494
# print("뉴스 기사의 최소 길이 : ", min(len(i) for i in x_train)) # 11
# print("뉴스 기사의 평균 길이 : ", sum(map(len, x_train)) / len(x_train)) # 239.3732444

# print("뉴스 기사의 최대 길이 : ", max(len(i) for i in x_valid)) # 1854
# print("뉴스 기사의 최소 길이 : ", min(len(i) for i in x_valid)) # 11
# print("뉴스 기사의 평균 길이 : ", sum(map(len, x_valid)) / len(x_valid)) # 232.7772

# print("뉴스 기사의 최대 길이 : ", max(len(i) for i in x_test)) # 2315
# print("뉴스 기사의 최소 길이 : ", min(len(i) for i in x_test)) # 7
# print("뉴스 기사의 평균 길이 : ", sum(map(len, x_test)) / len(x_test)) # 230.8042

# exit()

################################## 패딩 #######################################
from tensorflow.keras.preprocessing.sequence import pad_sequences
x_train = pad_sequences(x_train,
                padding = 'pre',    # 'post' default pre
                maxlen = 2500,
                truncating = 'pre', # 'post' default pre
                )

# x_valid = pad_sequences(x_valid,
#                 padding = 'pre',    # 'post' default pre
#                 maxlen = 2500,
#                 truncating = 'pre', # 'post' default pre
#                 )

x_test = pad_sequences(x_test,
                padding = 'pre',    # 'post' default pre
                maxlen = 2500,
                truncating = 'pre', # 'post' default pre
                )

# print(x_train.shape) # (22500, 2494)
# print(x_vlaid.shape) # (2500, 1854)
# print(x_test.shape) # (25000, 2315)

############################## Scaler 적용 ###################################
# scaler = MinMaxScaler()
# # scaler = StandardScaler()
# # scaler = MaxAbsScaler()
# # scaler = RobustScaler()
# # SMOTE 적용된 최종 학습 데이터로 fit 및 transform
# x_train = scaler.fit_transform(x_train)
# # 검증 데이터와 테스트 데이터에는 transform만 적용
# x_valid = scaler.transform(x_valid)

# x_test = scaler.transform(x_test)

############################### Model ################################
from tensorflow.keras.layers import Embedding

model = Sequential()
model.add(Embedding(25000, 16))
model.add(SimpleRNN(10, activation='relu'))

model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=['acc']
            )

es1 = EarlyStopping(monitor='acc', mode='max', verbose=1,
                   patience=esPatience, restore_best_weights=True)

hist = model.fit(x_train, y_train,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=1,
                #  validation_data=(x_valid, y_valid),
                #  callbacks=[es1],
                )

######################### 평가, 예측 ####################################
results = model.evaluate(x_test, y_test)

print('loss : ', results[0])
print('acc : ', results[1])


# loss :  0.6997604966163635
# acc :  0.8303999900817871
