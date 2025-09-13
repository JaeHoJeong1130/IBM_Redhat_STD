# https://dacon.io/competitions/official/236068/leaderboard

import sklearn as sk
import numpy as np
import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

# 1. data
path = 'c:/study2505/_data/dacon/diabetes/'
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

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold

n_split = 5
kfold = KFold(n_splits= n_split, shuffle=True, random_state=42)

parameters = [
    {"n_estimators":[100, 500], "max_depth":[6, 10, 12],
     "learning_rate":[0.1, 0.01, 0.001]},
    {"max_depth":[6, 8, 10, 12], "learning_rate":[0.1, 0.01, 0.001]},
    {"min_child_weight":[2, 3, 5, 10], "learning_rate":[0.1, 0.01, 0.001]}
]

# 2. 모델
xgb = XGBClassifier(tree_method='hist', device='cuda', random_state=42)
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
                            ascending=True).to_csv(path + 'm15_gs_cv_dacon_diabetes_results.csv')

# acc :  [0.6870229  0.73282443 0.73076923 0.75384615 0.82307692] 
# 평균 acc :  0.7455

# acc :  [0.76190476 0.69230769 0.75       0.77884615 0.79807692] 
# 평균 acc :  0.7562

# 최적의 매개변수 :  XGBClassifier(base_score=None, booster=None, callbacks=None,
#               colsample_bylevel=None, colsample_bynode=None,
#               colsample_bytree=None, device='cuda', early_stopping_rounds=None,
#               enable_categorical=False, eval_metric=None, feature_types=None,
#               feature_weights=None, gamma=None, grow_policy=None,
#               importance_type=None, interaction_constraints=None,
#               learning_rate=0.01, max_bin=None, max_cat_threshold=None,
#               max_cat_to_onehot=None, max_delta_step=None, max_depth=12,
#               max_leaves=None, min_child_weight=None, missing=nan,
#               monotone_constraints=None, multi_strategy=None, n_estimators=100,
#               n_jobs=None, num_parallel_tree=None, ...)
# 최적의 파라미터 :  {'learning_rate': 0.01, 'max_depth': 12, 'n_estimators': 100}
# best_score :  0.7658241758241758
# c:\Users\sean1\anaconda3\envs\thy\Lib\site-packages\xgboost\core.py:729: UserWarning: [19:09:10] WARNING: C:\actions-runner\_work\xgboost\xgboost\src\common\error_msg.cc:58: Falling back to prediction using DMatrix due to mismatched devices. This might lead to higher memory usage and slower performance. XGBoost is running on: cuda:0, while the input data is on: cpu.
# Potential solutions:
# - Use a data structure that matches the device ordinal in the booster.
# - Set the device for booster before call to inplace_predict.

# This warning will only be shown once.

#   return func(**kwargs)
# model.score :  0.7175572519083969
# 걸린 시간 :  96.04 초

# model.score :  0.6870229007633588
# 걸린 시간 :  54.29 초
