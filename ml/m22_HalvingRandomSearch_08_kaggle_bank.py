# https://www.kaggle.com/competitions/playground-series-s4e1/

import sklearn as sk
import numpy as np
import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier, XGBRegressor

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

# from imblearn.over_sampling import SMOTE

# 1. 데이터
path = "c:/study2505/_data/kaggle/bank/"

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

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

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
                            ascending=True).to_csv(path + 'm15_gs_cv_kaggle_bank_results.csv')

# acc :  [0.85357651 0.85133457 0.85412185 0.85039537 0.85142095] 
# 평균 acc :  0.8522

# acc :  [0.8519491  0.85470949 0.85164613 0.8516798  0.85326197] 
# 평균 acc :  0.8526

# 최적의 매개변수 :  XGBRegressor(base_score=None, booster=None, callbacks=None,
#              colsample_bylevel=None, colsample_bynode=None,
#              colsample_bytree=None, device='cuda', early_stopping_rounds=None,
#              enable_categorical=False, eval_metric=None, feature_types=None,
#              feature_weights=None, gamma=None, grow_policy=None,
#              importance_type=None, interaction_constraints=None,
#              learning_rate=0.1, max_bin=None, max_cat_threshold=None,
#              max_cat_to_onehot=None, max_delta_step=None, max_depth=None,
#              max_leaves=None, min_child_weight=10, missing=nan,
#              monotone_constraints=None, multi_strategy=None, n_estimators=None,
#              n_jobs=None, num_parallel_tree=None, ...)
# 최적의 파라미터 :  {'learning_rate': 0.1, 'min_child_weight': 10}
# best_score :  0.4103675365447998
# model.score :  0.4032500386238098
# 걸린 시간 :  461.64 초

# model.score :  0.4029420018196106
# 걸린 시간 :  85.81 초
