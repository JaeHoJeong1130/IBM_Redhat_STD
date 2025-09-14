# https://www.kaggle.com/competitions/otto-group-product-classification-challenge/overview

# https://www.kaggle.com/competitions/otto-group-product-classification-challenge/overview

import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier, XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

path = 'c:/study2505/_data/kaggle/otto/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [200000 rows x 201 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [200000 rows x 200 columns]
submission_csv = pd.read_csv(path + 'sampleSubmission.csv')

##################### 결측치 확인 -> 없음 ######################
# print(train_csv.isnull().sum().sum())
# print(test_csv.isnull().sum().sum())

############################## x, y ############################
# 제거할 컬럼
# deleteCol = []
# train_csv = train_csv.drop(deleteCol, axis = 1)
# test_csv = test_csv.drop(deleteCol, axis = 1)

# x, y 생성
x = train_csv.drop(['target'], axis = 1)
y = train_csv['target']

# print(pd.value_counts(y))
# Class_2    16122
# Class_6    14135
# Class_8     8464
# Class_3     8004
# Class_9     4955
# Class_7     2839
# Class_5     2739
# Class_4     2691
# Class_1     1929

##################### 원 핫 인코딩 ##############################
y = pd.get_dummies(y)

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 100000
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
esPatience = 100
lrPatience = 20
count = 0

#################### 1. 초기 분할 (학습+검증용 / 최종 테스트용) #################################
# 기존 코드에서 이 부분이 x_train, x_test, y_train, y_test를 만듭니다.
# 이름을 명확히 하기 위해 x_temp_train, y_temp_train으로 받겠습니다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

# 셔플 한번
x_train, y_train = shuffle(x_train, y_train, random_state=myRand)

############################## 3. Scaler 적용 ###################################
# scaler = MinMaxScaler()
# scaler = StandardScaler()
scaler = MaxAbsScaler()
# scaler = RobustScaler()

x_train = scaler.fit_transform(x_train)
# 검증 데이터와 테스트 데이터에는 transform만 적용
x_test = scaler.transform(x_test)

test_csv = scaler.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링


n_split = 5
kfold = KFold(n_splits= n_split, shuffle=True, random_state=42)

parameters = [
    {"n_estimators":[100, 500], "max_depth":[6, 10, 12],
     "learning_rate":[0.1, 0.01, 0.001]},
    {"max_depth":[6, 8, 10, 12], "learning_rate":[0.1, 0.01, 0.001]},
    {"min_child_weight":[2, 3, 5, 10], "learning_rate":[0.1, 0.01, 0.001]}
]

# 2. 모델
xgb = XGBRegressor(tree_method='hist', device='cuda', random_state=42)
model = HalvingRandomSearchCV(xgb, parameters, cv=kfold,
                     verbose=1,
                     refit=True, # 여기서 +1번 돈다
                     n_jobs=6,
                     random_state=333,
                     factor=3,                  # 배수 : min_resources * factor
                                                # n_candidates / factor
                     min_resources=30,          # 1 iter 때의 최소 훈련 행의 개수
                     max_resources=x_train.shape[0],         # 데이터 행의 개수(n_samples)
                     )


import time
# 3. 훈련
start = time.time()
model.fit(x_train, y_train)
end = time.time()

print('최적의 매개변수 : ', model.best_estimator_)
print('최적의 파라미터 : ', model.best_params_)

# 4. 평가, 예측
print('best_score : ', model.best_score_)
print('model.score : ', model.score(x_test, y_test))

# y_pred = model.predict(x_test)
# print('accuracy_score : ', accuracy_score(y_test, y_pred))

print('걸린 시간 : ', round(end - start, 2), '초')

#################################################################################
import pandas as pd

print(pd.DataFrame(model.cv_results_).sort_values(
                                    'rank_test_score',  # 오름차순 정렬
                                    ascending=True))

print(pd.DataFrame(model.cv_results_).columns)

path = './_save/m15_cv_results/'
pd.DataFrame(model.cv_results_).sort_values(
                            'rank_test_score',  # 오름차순 정렬
                            ascending=True).to_csv(path + 'm15_gs_cv_kaggle_otto_results.csv')


# model.score :  0.4267961084842682
# 걸린 시간 :  600.22 초
