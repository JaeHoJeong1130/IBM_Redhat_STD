# https://dacon.io/competitions/official/236068/leaderboard

import sklearn as sk
import numpy as np
import time
import tensorflow as tf
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error


# 1. data
path = './_data/dacon/diabetes/'
# path = './/_data//kaggle//bike//'
# path = '.\\_data\\kaggle\\bike\\'
# 역슬래시 하나만 쓰는건 예약어가 많아서 불편함
# path = '.\_data\kaggle\bike\\'   # , \n, \a, \b 등 예약된 애들빼고는 다됨

# path = 'c:/study2505/_data/kaggle/bike/'

######################### 결측치 처리 ######################################

df = pd.read_csv(path + "train.csv", index_col = 0)
# 'Pregnancies' 컬럼을 제외하고 0을 NaN으로 변경
cols_to_replace = df.columns.difference(["Pregnancies", "Outcome"])  # 제외할 컬럼 설정
df[cols_to_replace] = df[cols_to_replace].replace(0, pd.NA)
# 각 열의 평균값으로 결측치 대체
df.fillna(df.mean(), inplace=True)
# 변경된 데이터를 다시 CSV 파일로 저장
df.to_csv(path + "new_train.csv", index=False)

df = pd.read_csv(path + "test.csv", index_col = 0)
# 'Pregnancies' 컬럼을 제외하고 0을 NaN으로 변경
cols_to_replace = df.columns.difference(["Pregnancies"])  # 제외할 컬럼 설정
df[cols_to_replace] = df[cols_to_replace].replace(0, pd.NA)
# 각 열의 평균값으로 결측치 대체
df.fillna(df.mean(), inplace=True)
# 변경된 데이터를 다시 CSV 파일로 저장
df.to_csv(path + "new_test.csv", index=False)

train_csv = pd.read_csv(path + 'new_train.csv')
test_csv = pd.read_csv(path + 'new_test.csv')
submission_csv = pd.read_csv(path + 'sample_submission.csv') # 여긴 데이트 타임 안빼는걸로

##################### x, y 분리 #########################
x = train_csv.drop(['DiabetesPedigreeFunction','Outcome'], axis = 1) # (652, 8) -> 652 7
y = train_csv['Outcome'] # (652, )

# 0과 1의 개수가 몇개인지 찾아보기
# print(pd.value_counts(y))
# print(pd.Series(y).value_counts())
# 0    424
# 1    228

##################### 소수 클래스 증폭 #########################
# smote = SMOTE(sampling_strategy='auto', random_state=42)  # sampling_strategy를 조정하면 증폭 비율 변경 가능
# x_resampled, y_resampled = smote.fit_resample(x, y)

# # 증폭된 데이터를 새로운 데이터프레임으로 저장
# train_resampled = pd.DataFrame(x_resampled, columns=x.columns)
# train_resampled['Outcome'] = y_resampled

# # 증폭된 데이터를 CSV로 저장
# train_resampled.to_csv(path + "train_balanced.csv", index=False)

# train_csv = pd.read_csv(path + 'train_balanced.csv')
# x = train_csv.drop(['Outcome'], axis = 1) # (848, 8)
# y = train_csv['Outcome'] # (848, )

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 256
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 50
lrPatience = 10
count = 0


x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=myRand,
    shuffle=True,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1, 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1, 1)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Conv2D(32, (1, 1), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(32, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (1, 1), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.3))

# model.add(Conv2D(128, (1, 1), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(Conv2D(128, (1, 1), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
# model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lrPatience, verbose=1)

start = time.time()

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks=[es],
                 )

end = time.time()

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print("걸린시간 : ", round(end - start, 2), "초")
print(f"최종 Loss : ", results)

# tf274cpu
# GPU X
# 걸린시간 :  3.02 초

# tf273gpu
# GPU O
# 걸린시간 : 5.99 초

# 13/13 - 0s - loss: 0.0039 - acc: 1.0000 - val_loss: 1.9303 - val_acc: 0.6762 - 21ms/epoch - 2ms/step

# 13/13 - 0s - loss: 0.3593 - acc: 0.7861 - val_loss: 0.6570 - val_acc: 0.7048 - 37ms/epoch - 3ms/step

# 걸린시간 :  4.37 초
# 최종 Loss :  0.16967985033988953
