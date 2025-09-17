import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor, CatBoostClassifier

#1. 데이터
# x, y = fetch_california_housing(return_X_y=True) # 회귀용 (주택 가격 예측 등)
x, y = load_breast_cancer(return_X_y=True) # 분류용 (유방암 여부)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42,
    stratify=y # // stratify는 회귀 문제에선 사용하지 않음 (분류 문제에만 사용)
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test) # 테스트 데이터는 transform만 (누설 방지)

#2-1. 모델
xgb = XGBClassifier()
rf = RandomForestClassifier()
cat = CatBoostClassifier(verbose=0)
lg = LGBMClassifier(verbose=0)

models = [xgb, rf, cat, lg]

train_list = [] # 학습 데이터 예측 결과 저장용
test_list = []  # 테스트 데이터 예측 결과 저장용

for model in models:
    model.fit(x_train, y_train)
    y_train_pred = model.predict(x_train) # xgb컬럼 / rf컬럼 / cat컬럼 / lg컬럼 // 훈련 데이터에 대한 예측
    y_test_pred = model.predict(x_test) # xgb + rf + cat + lg // 테스트 데이터에 대한 예측
    
    train_list.append(y_train_pred)
    test_list.append(y_test_pred)
    
    score = accuracy_score(y_test, y_test_pred)
    class_name = model.__class__.__name__   # 모델 클래스 이름 문자열 추출
    print('{0} accuracy : {1:.4f}'.format(class_name, score))
    
# XGBClassifier accuracy : 0.9474
# RandomForestClassifier accuracy : 0.9474
# CatBoostClassifier accuracy : 0.9561
# LGBMClassifier accuracy : 0.9649

# (4, 455) → (455, 4)로 전치하여 스태킹 입력 만들기 (각 모델 예측 결과를 feature처럼 사용)
x_train_new = np.array(train_list).T
# print(x_train_new)
print(x_train_new.shape)
# (455, 4)

x_test_new = np.array(test_list).T
# print(x_test_new)
print(x_test_new.shape)
# (114, 4)

# 2-2 모델
# 스태킹 모델: 이전 모델들의 예측 결과를 입력으로 사용하는 메타 모델
model2 = RandomForestClassifier(verbose=0)
model2.fit(x_train_new, y_train)
y_pred2 = model2.predict(x_test_new)
score2 = accuracy_score(y_test, y_pred2)
print('{0} 스태킹 결과 :'.format(model2.__class__.__name__), score2)

# CatBoostClassifier 스태킹 결과 : 0.956140350877193
# XGBClassifier 스태킹 결과 : 0.9473684210526315
# LGBMClassifier 스태킹 결과 : 0.9473684210526315
# RandomForestClassifier 스태킹 결과 : 0.9649122807017544
