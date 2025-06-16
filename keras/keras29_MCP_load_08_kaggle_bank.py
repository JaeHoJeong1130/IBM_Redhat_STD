# https://www.kaggle.com/competitions/playground-series-s4e1/

import numpy as np
import pandas as pd
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping


from tensorflow.keras.layers import Dropout
from imblearn.over_sampling import SMOTE

# 1. 데이터
path = "./_data/kaggle/bank/"

train_csv = pd.read_csv(path + "train.csv", index_col=0)    # [165034 rows x 13 columns]
test_csv = pd.read_csv(path + "test.csv", index_col=0)      # [110023 rows x 12 columns]
submission_csv = pd.read_csv(path + "sample_submission.csv")


# print(train_csv)
# print(test_csv)
# print(train_csv.head())
# print(train_csv.tail())
# print(train_csv.head(10))

# print(train_csv.isna().sum()) # 문제없음
# print(test_csv.isna().sum()) # 문제없음

# print(train_csv.columns)
# ['CustomerId', 'Surname', 'CreditScore ', 'Geography ', 'Gender ', 'Age',
#        'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard ', 'IsActiveMember ?',
#        'EstimatedSalary', 'Exited']

# 문자 데이터 수치화!!!
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
train_csv['Geography'] = le.fit_transform(train_csv['Geography'])
train_csv['Gender'] = le.fit_transform(train_csv['Gender'])
train_csv['Surname'] = le.fit_transform(train_csv['Surname'])

# le.fit(train_csv['Geography'])
# train_csv['Geography'] = le.transform(train_csv['Geography'])

test_csv['Geography'] = le.fit_transform(test_csv['Geography'])
test_csv['Gender'] = le.fit_transform(test_csv['Gender'])
test_csv['Surname'] = le.fit_transform(test_csv['Surname'])
# print(train_csv['Geography'].value_counts())
# 0    94215
# 2    36213
# 1    34606
# print(train_csv['Gender'].value_counts())
# 1    93150
# 0    71884

train_csv = train_csv.drop(["CustomerId", "Surname", "CreditScore"], axis = 1) # [165034 rows x 9 columns]
test_csv = test_csv.drop(["CustomerId", "Surname", "CreditScore"], axis = 1)   # [165034 rows x 8 columns]

x = train_csv.drop(['Exited'], axis = 1)    # 165034, 8
y = train_csv['Exited']                     # 165034,

# 0과 1의 개수가 몇개인지 찾아보기
# print(pd.value_counts(y))
# 0    130113
# 1     34921

##################### 소수 클래스 증폭 #########################
smote = SMOTE(sampling_strategy='auto', random_state=42)  # sampling_strategy를 조정하면 증폭 비율 변경 가능
x_resampled, y_resampled = smote.fit_resample(x, y)

# 증폭된 데이터를 새로운 데이터프레임으로 저장
train_resampled = pd.DataFrame(x_resampled, columns=x.columns)
train_resampled['Exited'] = y_resampled

# 증폭된 데이터를 CSV로 저장
train_resampled.to_csv(path + "train_balanced.csv", index=False)

train_csv = pd.read_csv(path + 'train_balanced.csv')

x = train_csv.drop(['Exited'], axis = 1)
y = train_csv['Exited']

##################### MinMax #########################
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer

# MinMaxScaler 적용
# scaler = MinMaxScaler()
# scaler = PowerTransformer(method='yeo-johnson')
scaler = StandardScaler()
# scaler = RobustScaler()


# # 학습 데이터에 대해 스케일링
# x = scaler.fit_transform(x_train)

# # 테스트 데이터에 대해 동일한 변환 적용
# test_csv = scaler.transform(test_csv)


###################### 변수 선언 ############################
num = 0.8
myRand = 55
maxRand = 0
myEpochs = 777777
myBatch = 1024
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

######################################찾은 랜덤으로 제일 좋은 값 구하기##############################################

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand,
    shuffle=True,
)

# 학습 데이터에 대해 스케일링
scaler.fit(x_train)
x_train = scaler.transform(x_train)
# 테스트 데이터에 대해 동일한 변환 적용
x_test = scaler.transform(x_test)
test_csv = scaler.transform(test_csv)

# # 2. 모델구성
# model = Sequential()
# model.add(Dense(128, input_dim = 9))
# model.add(Dense(64, activation = 'relu'))
# model.add(Dense(32, activation = 'relu'))
# model.add(Dense(16, activation = 'relu'))
# model.add(Dense(1, activation = 'sigmoid'))

# # 3. 컴파일, 훈련
# model.compile(loss = 'binary_crossentropy', optimizer = 'adam',
#             metrics = ['acc'])

# es = EarlyStopping(
#     monitor = 'val_loss',
#     mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
#     patience = myPatience,
#     restore_best_weights = True,
# )

# ######################### mcp 세이브 파일명 만들기 ####################################
# from tensorflow.python.keras.callbacks import ModelCheckpoint
# import datetime
# date = datetime.datetime.now()
# # print(date)
# # print(type(date))
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/08_kaggle_bank/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

# hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
#                 verbose = 2,
#                 validation_split = 0.2,
#                 callbacks = [es, mcp],
#                 )

# ######################### 마지막 세이브 ####################################
# model.save(path + 'keras28_MCP.h5')

######################### 로드 ####################################
from tensorflow.keras.models import load_model
path = './_save/keras28_mcp/08_kaggle_bank/'
model = load_model(path + 'keras28_MCP.h5')

# 4. 평가, 예측
results = model.evaluate(x_test, y_test)
y_predict = model.predict(x_test)
y_predict = np.round(y_predict)
accScore = accuracy_score(y_test, y_predict)

if MaxAccScore < accScore:
    MaxAccScore = accScore
        
print(f"myEpochs : {myEpochs}, patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, MaxAcc : {MaxAccScore}")
print('rand_state : ', myRand)

######################### 파일 맹글기 ###########################
# path = "./_data/kaggle/bank/"
# y_submit = model.predict(test_csv)

# # y_submit = np.round(y_submit)

# submission_csv['Exited'] = y_submit

# submission_csv.to_csv(path + 'sample_submission_0604_1.csv', index=False)


# myEpochs : 777777, patience : 200, myBatch_size : 1024, loss : 0.27591070532798767, acc : 0.8798, MaxAcc : 0.8797986396649118
# rand_state :  55

# myEpochs : 777777, patience : 200, myBatch_size : 1024, loss : 0.27591070532798767, acc : 0.8798, MaxAcc : 0.8797986396649118
# rand_state :  55
