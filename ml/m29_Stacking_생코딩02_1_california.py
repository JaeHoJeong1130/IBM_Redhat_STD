import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

#1. 데이터
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42,
    # stratify=y // stratify는 회귀 문제에선 사용하지 않음 (분류 문제에만 사용)
)

#2-1. 모델
xgb = XGBRegressor()
rf = RandomForestRegressor()
cat = CatBoostRegressor(verbose=0)
lg = LGBMRegressor()

models = [xgb, rf, cat, lg]

train_list = [] # 학습 데이터 예측 결과 저장용
test_list = []  # 테스트 데이터 예측 결과 저장용

for model in models:
    model.fit(x_train, y_train)
    y_train_pred = model.predict(x_train) # xgb컬럼 / rf컬럼 / cat컬럼 / lg컬럼 // 훈련 데이터에 대한 예측
    y_test_pred = model.predict(x_test) # xgb + rf + cat + lg // 테스트 데이터에 대한 예측
    
    train_list.append(y_train_pred)
    test_list.append(y_test_pred)
    
    score = r2_score(y_test, y_test_pred)
    class_name = model.__class__.__name__   # 모델 클래스 이름 문자열 추출
    print('{0} R2 : {1:.4f}'.format(class_name, score))
    
# XGBRegressor R2 : 0.7894
# RandomForestRegressor R2 : 0.7704
# CatBoostRegressor R2 : 0.8249
# LGBMRegressor R2 : 0.8117

x_train_new = np.array(train_list).T
print(x_train_new)
print(x_train_new.shape)
# (16512, 4)

x_test_new = np.array(test_list).T
print(x_test_new)
print(x_test_new.shape)
# (4128, 4)

# 2-2 모델
model2 = RandomForestRegressor(verbose=0)
model2.fit(x_train_new, y_train)
y_pred2 = model2.predict(x_test_new)
score2 = r2_score(y_test, y_pred2)
print('스태킹 결과 :', score2)

# Cat -> 스태킹 결과 : 0.7846303531635288
# XGB -> 스태킹 결과 : 0.7834066593389698
# LGBM -> 스태킹 결과 : 0.7855959543443096
# Random -> 스태킹 결과 : 0.7856527441323806
# 스태킹 이후에 성능이 더 안 좋음
