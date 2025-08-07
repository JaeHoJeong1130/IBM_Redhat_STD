# https://www.kaggle.com/competitions/nlp-getting-started/data

import time
import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU
from tensorflow.keras.callbacks import EarlyStopping

from tensorflow.python.keras.layers.merge import concatenate, Concatenate

from tensorflow_addons.metrics import F1Score

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

############################# 변수 선언 ###############################
num = 0.5
# myDim = x.shape[1]
myEpochs = 100
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
accScore = 0
MaxAccScore = 0
esPatience = 20
lrPatience = 250
count = 0

ttsRand = 190
smoteRand = 55
xgbRand = 1
random.seed(xgbRand)
np.random.seed(xgbRand)

############################# 데이터 불러오기 ###############################
path = 'c:/study2505/_data/kaggle/nlp-getting-started/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0)
test_csv = pd.read_csv(path + 'test.csv', index_col = 0)
submission_csv = pd.read_csv(path + 'sample_submission.csv')

# print(train_csv) # [7613 rows x 4 columns]
# print(test_csv) # [3263 rows x 3 columns]

##################### 결측치 확인 -> 많음 ######################
# print(train_csv.isnull().sum().sum()) # 2594
# print(test_csv.isnull().sum().sum()) # 1131


############################# 결측치 채우기 ###############################
def merger_text(df):
    df['keyword'] = df['keyword'].fillna('unknownKey') 
    df['location'] = df['location'].fillna('unknownLoc').str.lower()
    df['text'] = df['text'] + ' keyword: ' + df['keyword'] + ' location: ' + df['location']
    
    return df

train_csv = merger_text(train_csv)
test_csv = merger_text(test_csv)

# 앙상블용 x 데이터
train1 = train_csv['keyword']
train2 = train_csv['location']
x1_pred = test_csv['keyword']
x2_pred = test_csv['location']

train_csv = train_csv.drop(columns=['keyword', 'location'])
test_csv = test_csv.drop(columns=['keyword', 'location'])

# print(train_csv) # [7613 rows x 2 columns]
# print(test_csv) # [3263 rows x 1 columns]
# exit()

################################## Tokenizer #######################################
# 합치기
combine_text = pd.concat([train_csv['text'], test_csv['text']], axis = 0)

# print(combine_datasets) # [10876 rows x 2 columns]

token = Tokenizer()
token.fit_on_texts(combine_text)

train_sq = token.texts_to_sequences(train_csv['text'])
test_sq = token.texts_to_sequences(test_csv['text'])

train1_sq = token.texts_to_sequences(train1)
train2_sq = token.texts_to_sequences(train2)
x1_pred_sq = token.texts_to_sequences(x1_pred)
x2_pred_sq = token.texts_to_sequences(x2_pred)

################################## Padding #######################################
# print("최대 길이 : ", max(len(i) for i in x_train['text'])) # 40
# print("최대 길이 : ", max(len(i) for i in x_test['text'])) # 36
# print("최대 길이 : ", max(len(i) for i in test_csv['text'])) # 40

x = pad_sequences(train_sq, padding='pre', maxlen=40, truncating='pre')
train1 = pad_sequences(train1_sq, padding='pre', maxlen=1) # keyword는 단어 1개
train2 = pad_sequences(train2_sq, padding='pre', maxlen=1) # location도 단어 1개로 가정

x_pred = pad_sequences(test_sq, padding='pre', maxlen=40, truncating='pre')
x1_pred = pad_sequences(x1_pred_sq, padding='pre', maxlen=1)
x2_pred = pad_sequences(x2_pred_sq, padding='pre', maxlen=1)

y = train_csv['target']

# print(len(token.word_index)) # 31717
vocab_size = len(token.word_index) + 1

################################## train_test_split #######################################
x_train, x_test, x1_train, x1_test, x2_train, x2_test, y_train, y_test = train_test_split(
    x, train1, train2, y, test_size = 0.3, random_state=ttsRand, 
    # stratify=y,
)

# print(x_train.shape) # (5329, 40)
# print(y_train.shape) # (5329,)
# print(x1_train.shape)
# print(x2_train.shape)


############################### Model ################################
# text
input = Input(shape = (40, ))
x = Embedding(vocab_size, 16)(input)
x = GRU(16, activation='relu')(x)
x = Dense(128)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.5)(x)

x = Dense(64)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.3)(x)

x = Dense(64)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.4)(x)

x = Dense(32)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.25)(x)
output = Dense(1)(x)

# keyword
input1 = Input(shape = (1, ))
x = Embedding(vocab_size, 4)(input1)
x = GRU(16, activation='relu')(x)
x = Dense(128)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.5)(x)

x = Dense(64)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.4)(x)

x = Dense(32)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.25)(x)
output1 = Dense(1)(x)

# location
input2 = Input(shape = (1, ))
x = Embedding(vocab_size, 4)(input2)
x = GRU(16, activation='relu')(x)
x = Dense(128)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.5)(x)

x = Dense(64)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.4)(x)

x = Dense(32)(x)
x = BatchNormalization()(x)
x = Activation('relu')(x)
x = Dropout(0.25)(x)
output2 = Dense(1)(x)

# merge
merge1 = Concatenate()
merge2 = merge1([output, output1, output2])
middle_output = Dense(32, activation = 'relu')(merge2)

# last
last_output = Dense(1, activation='sigmoid')(middle_output)

model = Model(inputs = [input, input1, input2], outputs = last_output)

model.compile(loss='binary_crossentropy',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=['acc', F1Score(num_classes=1, threshold=0.5, name='f1_score')]
            )

es1 = EarlyStopping(monitor='loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)
es2 = EarlyStopping(monitor='val_f1_score', mode='max', verbose=1,
                   patience=esPatience, restore_best_weights=True)

hist = model.fit(x = [x_train, x1_train, x2_train], y = y_train,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=1,
                #  validation_data=(x_valid, y_valid),
                #  callbacks=[es1],
                )

######################### 평가, 예측 ####################################
results = model.evaluate([x_test, x1_test, x2_test], y_test)

threshold = 0.5 # 낮출수록 Recall 증가, 높이면 Precision 증가
y_predict = (model.predict([x_test, x1_test, x2_test]) > threshold).astype(int)

accScore = accuracy_score(y_test, y_predict)
f1Score = f1_score(y_test, y_predict, average='binary')  # binary classification에 적합
    
print(f"patience : {esPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 8)}, F1Score : {f1Score}")

######################### 파일 맹글기 ###########################
import datetime
date = datetime.datetime.now()
date_str = date.strftime("%m%d_%H%M")

######################### 마지막 세이브 ####################################
MWpath = 'c:/study2505/_save/kaggle/nlp-getting-started/'
model.save(MWpath + date_str + 'model_weights.h5')

Fpath = 'c:/study2505/_data/kaggle/nlp-getting-started/sub/'

filename = '_esb.csv'
f1_str = str(np.round(f1Score, 6))
myFilepath = "".join([Fpath, 'sample_submission_', date_str, '_', f1_str, filename])

y_submit_probabilities = model.predict([x_pred, x1_pred, x2_pred])
y_submit = (y_submit_probabilities > threshold).astype(int)

submission_csv['target'] = y_submit

submission_csv.to_csv(myFilepath, index=False)

print(date_str)
