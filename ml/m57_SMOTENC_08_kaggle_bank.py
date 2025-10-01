# https://www.kaggle.com/competitions/playground-series-s4e1/

import sklearn as sk
import numpy as np
import time
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.metrics import accuracy_score

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

# from imblearn.over_sampling import SMOTE

# 1. 데이터
path = '/home/jjh/Project/_data/kaggle/bank/'

train_csv = pd.read_csv(path + "train.csv", index_col=0)    # [165034 rows x 13 columns]
test_csv = pd.read_csv(path + "test.csv", index_col=0)      # [110023 rows x 12 columns]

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
# smote = SMOTE(sampling_strategy='auto', random_state=42)  # sampling_strategy를 조정하면 증폭 비율 변경 가능
# x_resampled, y_resampled = smote.fit_resample(x, y)

# 증폭된 데이터를 새로운 데이터프레임으로 저장
train_resampled = pd.DataFrame(x, columns=x.columns)
train_resampled['Exited'] = y

# 증폭된 데이터를 CSV로 저장
train_resampled.to_csv(path + "train_balanced.csv", index=False)

train_csv = pd.read_csv(path + 'train_balanced.csv')

x = train_csv.drop(['Exited'], axis = 1)
y = train_csv['Exited']


###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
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
esPatience = 50
lrPatience = 10
count = 0

######################################찾은 랜덤으로 제일 좋은 값 구하기##############################################

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand,
    shuffle=True,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

from imblearn.over_sampling import SMOTE, SMOTENC
categorical_features_indices = [0, 1]  # ['Geography', 'Gender']의 컬럼 인덱스
smotenc = SMOTENC(categorical_features=categorical_features_indices, random_state=42)
x_resampled, y_resampled = smotenc.fit_resample(x_train, y_train)

model = Sequential()
model.add(Dense(10, input_shape=(x_train.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='softmax'))

model.compile(loss='binary_crossentropy',
              optimizer='adam', metrics=['acc'])

model.fit(x_train, y_train,
          epochs = 100,
          )

# acc :  [0.85357651 0.85133457 0.85412185 0.85039537 0.85142095] 
# 평균 acc :  0.8522

# acc :  [0.8519491  0.85470949 0.85164613 0.8516798  0.85326197] 
# 평균 acc :  0.8526


