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

from sklearn.model_selection import KFold
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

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

#############
n_models = len(models)
n_train = x_train.shape[0]
n_test = x_test.shape[0]

train_meta = np.zeros((n_train, n_models))
test_meta = np.zeros((n_test, n_models))

for i, model in enumerate(models):
    test_fold_preds = []
    print(f"\n[{model.__class__.__name__}]")

    for train_idx, val_idx in kfold.split(x_train):
        x_tr, x_val = x_train[train_idx], x_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model.fit(x_tr, y_tr)
        train_meta[val_idx, i] = model.predict(x_val)
        test_fold_preds.append(model.predict(x_test))

    test_meta[:, i] = np.mean(test_fold_preds, axis=0)

    # 성능 확인 (참고용)
    score = r2_score(y_test, test_meta[:, i])
    print(f"Test R2: {score:.4f}")
#############

# [XGBRegressor]
# Test R2: 0.8480

# [RandomForestRegressor]
# Test R2: 0.8049

# [CatBoostRegressor]
# Test R2: 0.8504

# [LGBMRegressor]
# Test R2: 0.8391

# 2-2 모델
model2 = LGBMRegressor(verbose=0)
model2.fit(train_meta, y_train)
y_pred2 = model2.predict(test_meta)
score2 = r2_score(y_test, y_pred2)
print('스태킹 결과 :', score2)

# Cat -> 스태킹 결과 : 0.8503555448773638
# XGB -> 스태킹 결과 : 0.8428869568860484
# LGBM -> 스태킹 결과 : 
# Random -> 스태킹 결과 : 0.8455491612467847
