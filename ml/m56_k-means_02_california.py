from sklearn.datasets import fetch_california_housing

import numpy as np

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler

from sklearn.metrics import mean_squared_error

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score

from sklearn.cluster import KMeans

import random
seed = 333
random.seed(seed)
np.random.seed(seed)

from sklearn.ensemble import BaggingRegressor, BaggingClassifier, VotingRegressor, VotingClassifier


x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=190, shuffle=True, 
    # stratify=y,
)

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


# 최고 점수(R2): 0.8358679276132328
# 최적 하이퍼파라미터: {'learning_rate': np.float64(0.0680069886658152), 'max_depth': np.float64(9.492499826709233), 
# 'num_leaves': np.float64(24.532581876056156), 'min_child_samples': np.float64(177.74146321261998), 
# 'min_child_weight': np.float64(17.136580598271063), 'subsample': np.float64(0.6603118204982997), 
# 'colsample_bytree': np.float64(0.8312450521726851), 'max_bin': np.float64(273.3894066462892), 
# 'reg_lambda': np.float64(9.426502212732464), 'reg_alpha': np.float64(0.8783026639713657)}
# Parameters: { "min_child_samples", "num_leaves" } are not used.

#   bst.update(dtrain, iteration=i, fobj=obj)

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8514

##################################################### Voting #########################################################################
# 최종점수 :  0.8533001548462601

##################################################### KNN #########################################################################
# 최종점수 :  0.7064714790778489
# R2 Score: 0.7064714790778489
# MSE (평균 제곱 오차): 0.3736944957974109
# RMSE (평균 제곱근 오차): 0.6113055666337506
