# https://www.kaggle.com/competitions/santander-customer-transaction-prediction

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

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

path = 'c:/study2505/_data/kaggle/santander/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [200000 rows x 201 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [200000 rows x 200 columns]
submission_csv = pd.read_csv(path + 'sample_submission.csv')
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
# 0    179902
# 1     20098

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 10000
myBatch = 9000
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

#################### 1. 초기 분할 (학습+검증용 / 최종 테스트용) #################################
# 기존 코드에서 이 부분이 x_train, x_test, y_train, y_test를 만듭니다.
# 이름을 명확히 하기 위해 x_temp_train, y_temp_train으로 받겠습니다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

############################## 3. Scaler 적용 ###################################
scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

test_csv = scaler.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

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
                            ascending=True).to_csv(path + 'm15_gs_cv_kaggle_santander_results.csv')

# 최적의 매개변수 :  XGBRegressor(base_score=None, booster=None, callbacks=None,
#              colsample_bylevel=None, colsample_bynode=None,
#              colsample_bytree=None, device='cuda', early_stopping_rounds=None,
#              enable_categorical=False, eval_metric=None, feature_types=None,
#              feature_weights=None, gamma=None, grow_policy=None,
#              importance_type=None, interaction_constraints=None,
#              learning_rate=0.1, max_bin=None, max_cat_threshold=None,
#              max_cat_to_onehot=None, max_delta_step=None, max_depth=6,
#              max_leaves=None, min_child_weight=None, missing=nan,
#              monotone_constraints=None, multi_strategy=None, n_estimators=500,
#              n_jobs=None, num_parallel_tree=None, ...)
# 최적의 파라미터 :  {'learning_rate': 0.1, 'max_depth': 6, 'n_estimators': 500}
# best_score :  0.24786924123764037
# model.score :  0.25303447246551514
# 걸린 시간 :  1931.93 초

# model.score :  0.050940632820129395
# 걸린 시간 :  71.22 초
