# https://www.kaggle.com/competitions/bike-sharing-demand/leaderboard


import sklearn as sk
import numpy as np
import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score

from sklearn.cluster import KMeans

import random
seed = 333
random.seed(seed)
np.random.seed(seed)

from sklearn.ensemble import BaggingRegressor, BaggingClassifier, VotingRegressor, VotingClassifier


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

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

# 1. data
path = '/home/jjh/Project/_data/kaggle/bike/'
# path = './/_data//kaggle//bike//'
# path = '.\\_data\\kaggle\\bike\\'
# 역슬래시 하나만 쓰는건 예약어가 많아서 불편함
# path = '.\_data\kaggle\bike\\'   # , \n, \a, \b 등 예약된 애들빼고는 다됨

# path = 'c:/study2505/_data/kaggle/bike/'

train_csv = pd.read_csv(path + 'train.csv')
test_csv = pd.read_csv(path + 'test.csv')

######################### 데이트타임 활용 ######################################
train_csv['datetime'] = pd.to_datetime(train_csv['datetime'])
train_csv['hour'] =  train_csv['datetime'].dt.hour
# train_csv['day'] =  train_csv['datetime'].dt.day
# train_csv['month'] =  train_csv['datetime'].dt.month
train_csv = train_csv.drop(columns=['datetime'])

test_csv['datetime'] = pd.to_datetime(test_csv['datetime'])
test_csv['hour'] =  test_csv['datetime'].dt.hour
# test_csv['day'] =  test_csv['datetime'].dt.day
# test_csv['month'] =  test_csv['datetime'].dt.month
test_csv = test_csv.drop(columns=['datetime'])

##################### x, y 분리 #########################
x = train_csv.drop(['casual', 'registered', 'count'], axis = 1) # (10886, N)
y = train_csv['count'] # (10886, )

###################### 시작 ############################
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = KMeans(n_clusters=2, init='k-means++',
               n_init=10, random_state=337)

model.fit(x_train, y_train)

results = model.score(x_test, y_test)
print('최종점수 : ', results)

y_pred = model.predict(x_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse) # MSE에 루트를 씌워 RMSE 계산

print(f'R2 Score: {r2}')
print(f'MSE (평균 제곱 오차): {mse}')
print(f'RMSE (평균 제곱근 오차): {rmse}')

# acc :  [0.84787095 0.84582719 0.85634323 0.84441183 0.84259934] 
# 평균 acc :  0.8474

# acc :  [0.84311558 0.85106679 0.84717933 0.85009519 0.842758  ] 
# 평균 acc :  0.8468

##############################################################################################################################
# 최고 점수(R2): 0.8668323755264282
# 최적 하이퍼파라미터: {'n_estimators': np.float64(402.6107558150191), 'learning_rate': np.float64(0.09385201630266929), 'max_depth': np.float64(7.306594135724111), 'min_child_weight': np.float64(1.9472118390870141), 'gamma': np.float64(1.1816161776014784), 'subsample': np.float64(0.5104008619070696), 'colsample_bytree': np.float64(0.9409894347126536), 'colsample_bylevel': np.float64(0.7983999498446488), 'reg_lambda': np.float64(54.778742194957644), 'reg_alpha': np.float64(4.51566820806633)}

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8665

##################################################### Voting #########################################################################
# 최종점수 :  0.8678567219988869

##################################################### KNN #########################################################################
# 최종점수 :  0.7690071172447946
# R2 Score: 0.7690071172447946
# MSE (평균 제곱 오차): 7788.4909825528
# RMSE (평균 제곱근 오차): 88.25242762979838
