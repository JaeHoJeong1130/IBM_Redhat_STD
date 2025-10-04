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

from sklearn.preprocessing import PolynomialFeatures
import xgboost as xgb

x, y = fetch_california_housing(return_X_y=True)

# print(x.shape) # (20640, 8)

pf = PolynomialFeatures(degree=2, include_bias=False,)
x = pf.fit_transform(x)
# print(x.shape) # (20640, 44)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=190, shuffle=True, 
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = xgb.XGBRegressor(random_state=42, n_estimators=1000, eval_metric='rmse')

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

# 최종점수 :  0.8328372377423059
# R2 Score: 0.8328372377423059
# MSE (평균 제곱 오차): 0.21281681235520888
# RMSE (평균 제곱근 오차): 0.461320726127939

