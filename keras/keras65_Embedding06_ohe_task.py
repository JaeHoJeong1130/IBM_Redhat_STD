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

docs = [
    '너무 재미있다', '참 최고에요', '참 잘만든 영화에요', 
    '추천하고 싶은 영화입니다.', '한 번 더 보고 싶어요', '글쎄', 
    '별로에요', '생각보다 지루해요', '연기가 어색해요', 
    '재미없어요', '너무 재미없다', '참 재밋네요', 
    '석준이 바보', '준희 잘생겼다', '이삭이 또 구라친다',
    '고양이는 귀엽다', '강아지는 사랑스럽다', '너무 너무 너무 맛있는 카레 우동',
    '돈가스는 맛있어', '단팥빵은 맛없어', '이삭이는 잘생겼다'
]

labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0])

token = Tokenizer()
token.fit_on_texts(docs) # 1. 단어 사전 생성 (반환값 없음)
data = token.texts_to_sequences(docs) # 2. 텍스트를 숫자 시퀀스로 변환
# print(token.word_index)
# {'너무': 1, '참': 2, '잘생겼다': 3, '재미있다': 4, '최고에요': 5, '잘만든': 6, 
#  '영화에요': 7, '추천하고': 8, '싶은': 9, '영화입니다': 10, '한': 11, '번': 12, 
#  '더': 13, '보고': 14, '싶어요': 15, '글쎄': 16, '별로에요': 17, '생각보다': 18, 
#  '지루해요': 19, '연기가': 20, '어색해요': 21, '재미없어요': 22, '재미없다': 23, 
#  '재밋네요': 24, '석준이': 25, '바보': 26, '준희': 27, '이삭이': 28, '또': 29, 
#  '구라친다': 30, '고양이는': 31, '귀엽다': 32, '강아지는': 33, '사랑스럽다': 34, 
#  '맛있는': 35, '카레': 36, '우동': 37, '돈가스는': 38, '맛있어': 39,
#  '단팥빵은': 40, '맛없어': 41, '이삭이는': 42}

################################## 패딩 #######################################
from tensorflow.keras.preprocessing.sequence import pad_sequences
padding_data = pad_sequences(data,
                padding = 'pre',    # 'post' default pre
                maxlen = 6,
                truncating = 'pre', # 'post' default pre
                )

# print(padding_data.shape) # (21, 6)
# print(padding_data)
# [[ 0  0  0  0  1  4]
#  [ 0  0  0  0  2  5]
#  [ 0  0  0  2  6  7]
#  [ 0  0  0  8  9 10]
#  [ 0 11 12 13 14 15]
#  [ 0  0  0  0  0 16]
#  [ 0  0  0  0  0 17]
#  [ 0  0  0  0 18 19]
#  [ 0  0  0  0 20 21]
#  [ 0  0  0  0  0 22]
#  [ 0  0  0  0  1 23]
#  [ 0  0  0  0  2 24]
#  [ 0  0  0  0 25 26]
#  [ 0  0  0  0 27  3]
#  [ 0  0  0 28 29 30]
#  [ 0  0  0  0 31 32]
#  [ 0  0  0  0 33 34]
#  [ 1  1  1 35 36 37]
#  [ 0  0  0  0 38 39]
#  [ 0  0  0  0 40 41]
#  [ 0  0  0  0 42  3]]

data = pd.get_dummies(padding_data.reshape(126))
# print(data.shape) # (126, 43)
data = np.array(data)
data = data.reshape(21, 6, -1)

x = data[:-1]
print(x.shape) # (20, 6, 43)
x_predict = data[-1]
x_predict = x_predict.reshape(1, 6, -1)
print(x_predict.shape) # (1, 6, 43)

###################### 변수 선언 ############################
num = 0.5
myRand = 334
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 5
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 300
lrPatience = 250
count = 0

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
model = Sequential()
model.add(Conv1D(filters = 10, kernel_size = 2, 
                 padding = 'same', input_shape = (x.shape[1], x.shape[2]),
                 activation='relu'))
model.add(Conv1D(9, 2, activation='relu'))
model.add(Flatten())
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
model.add(Dense(1, activation = 'sigmoid'))

# custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.00005)
model.compile(loss='binary_crossentropy',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            )


es1 = EarlyStopping(monitor='loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_f1_score', factor=0.5, patience=lrPatience, verbose=1)

hist = model.fit(x, labels,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 callbacks=[es1],
                )

######################### 평가, 예측 ####################################

y_predict = np.round(model.predict(x_predict))

print(y_predict)

# [[0.9991841]]
# [[1.]]
