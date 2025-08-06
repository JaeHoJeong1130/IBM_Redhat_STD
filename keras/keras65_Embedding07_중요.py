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
    '이삭이 참 잘생겼다',
]

labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0])

token = Tokenizer()
token.fit_on_texts(docs) # 1. 단어 사전 생성 (반환값 없음)
data = token.texts_to_sequences(docs) # 2. 텍스트를 숫자 시퀀스로 변환
# print(token.word_index)
# {'참': 1, '너무': 2, '잘생겼다': 3, '이삭이': 4, '재미있다': 5, 
#  '최고에요': 6, '잘만든': 7, '영화에요': 8, '추천하고': 9, '싶은': 10, 
#  '영화입니다': 11, '한': 12, '번': 13, '더': 14, '보고': 15, '싶어요': 16, 
#  '글쎄': 17, '별로에요': 18, '생각보다': 19, '지루해요': 20, '연기가': 21, 
#  '어색해요': 22, '재미없어요': 23, '재미없다': 24, '재밋네요': 25, 
#  '석준이': 26, '바보': 27, '준희': 28, '또': 29, '구라친다': 30}

################################## 패딩 #######################################
from tensorflow.keras.preprocessing.sequence import pad_sequences
padding_data = pad_sequences(data,
                padding = 'pre',    # 'post' default pre
                maxlen = 5,
                truncating = 'pre', # 'post' default pre
                )

# print(padding_data.shape) # (16, 5)
# print(padpadding_datading_x)
# [[ 0  0  0  2  5]
#  [ 0  0  0  1  6]
#  [ 0  0  1  7  8]
#  [ 0  0  9 10 11]
#  [12 13 14 15 16]
#  [ 0  0  0  0 17]
#  [ 0  0  0  0 18]
#  [ 0  0  0 19 20]
#  [ 0  0  0 21 22]
#  [ 0  0  0  0 23]
#  [ 0  0  0  2 24]
#  [ 0  0  0  1 25]
#  [ 0  0  0 26 27]
#  [ 0  0  0 28  3]
#  [ 0  0  4 29 30]
#  [ 0  0  4  1  3]]

data = pd.get_dummies(padding_data.reshape(80))
print(data.shape) # (80, 31)
data = np.array(data)
data = data.reshape(16, 5, -1)

x = data[:-1]
# print(x.shape) # (15, 5, 31, 1)
x_predict = data[-1]
x_predict = x_predict.reshape(1, 5, -1)
# print(x_predict.shape) # (5, 31, 1)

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
from tensorflow.keras.layers import Embedding

model = Sequential()
# 임베딩 1.
# model.add(Embedding(input_dim = 31, output_dim = 100, input_length = 5))
    # input_dim : 단어 사전의 개수(말 뭉치의 개수)
    # output_dim : 다음 레이어로 전달하는 노드의 개수 (조절가능)
    # input_length : (N, 5), 컬럼의 개수, 문장의 시퀀스의 개수
        # 모르면 쓰지말고(알아서 조절해줌), 알면 제대로 넣어라

# 임베딩 2.
# model.add(Embedding(input_dim = 31, output_dim = 100))
    # input_length 명시 안해도 잘 돔

# 임베딩 3.
# model.add(Embedding(input_dim = 133, output_dim = 100))
    # input_dim 많게 : 자원 낭비
# model.add(Embedding(input_dim = 13, output_dim = 100))
    # input_dim 적게 : 성능 저하
    
# 임베딩 4.
model.add(Embedding(31, 100))
# model.add(Embedding(31, 100, 5)) # ValueError: Could not interpret initializer identifier: 5
# model.add(Embedding(31, 100, input_lenght = 5))
# model.add(Embedding(31, 100, input_lenght = 6)) # 에러
# model.add(Embedding(31, 100, input_lenght = 1)) # 1은 먹힘

model.add(LSTM(16, activation='relu'))
model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation = 'sigmoid'))

# model.summary()
# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  embedding (Embedding)       (None, 5, 100)            3100

#  lstm (LSTM)                 (None, 16)                7488
#           ...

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
