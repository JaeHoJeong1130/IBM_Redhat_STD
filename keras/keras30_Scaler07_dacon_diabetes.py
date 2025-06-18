# https://dacon.io/competitions/official/236068/leaderboard

import numpy as np
import pandas as pd
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping

from imblearn.over_sampling import SMOTE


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
num = 0.9
myRand = 1
maxRand = 0
myEpochs = 999999
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 200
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

# 2. 모델구성
model = Sequential()
model.add(Dense(128, input_dim = 7))
model.add(Dense(128, activation = 'relu'))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1, activation = 'sigmoid'))

# 3. 컴파일, 훈련
model.compile(loss = 'binary_crossentropy', optimizer = 'adam',
            metrics = ['acc'])

es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = myPatience,
    restore_best_weights = True,
)

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/07_dacon_diabetes/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                verbose = 0,
                validation_split = 0.2,
                callbacks = [es])

######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

# 4. 평가, 예측
results = model.evaluate(x_test, y_test)
y_predict = model.predict(x_test)
y_predict = np.round(y_predict)
accScore = accuracy_score(y_test, y_predict)
        
print(f"myEpochs : {myEpochs}, patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, MaxAcc : {MaxAccScore}")
print('rand_state : ', myRand)

######################### 파일 맹글기 ###########################
path = './_data/dacon/diabetes/'

test_csv = test_csv.drop(['DiabetesPedigreeFunction'], axis = 1)
y_submit = model.predict(test_csv)

y_submit = np.round(y_submit)

submission_csv['Outcome'] = y_submit

submission_csv.to_csv(path + 'sample_submission_0604_1.csv', index=False)


# myEpochs : 999999, patience : 200, myBatch_size : 32, loss : 0.44215360283851624, acc : 0.7939, MaxAcc : 0
# rand_state :  1

# scaler = MinMaxScaler()
# myEpochs : 999999, patience : 200, myBatch_size : 32, loss : 0.4154331684112549, acc : 0.8168, MaxAcc : 0
# rand_state :  1
# scaler = StandardScaler()
# myEpochs : 999999, patience : 200, myBatch_size : 32, loss : 0.412396103143692, acc : 0.8321, MaxAcc : 0
# rand_state :  1
# scaler = MaxAbsScaler()
# myEpochs : 999999, patience : 200, myBatch_size : 32, loss : 0.4240196943283081, acc : 0.8168, MaxAcc : 0
# rand_state :  1
# scaler = RobustScaler()
# myEpochs : 999999, patience : 200, myBatch_size : 32, loss : 0.4496921896934509, acc : 0.8092, MaxAcc : 0
# rand_state :  1
