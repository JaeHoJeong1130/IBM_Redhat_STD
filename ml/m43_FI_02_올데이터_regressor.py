#  Iris 데이터셋에 대해 다양한 트리 기반 모델의 성능 및 feature 중요도를 비교

from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

seed = 123
random.seed(seed)
np.random.seed(seed)

#1. 데이터
data1 = fetch_california_housing()
data2 = load_diabetes()

datasets = [data1, data2]
dataset_name = ['cancer', 'wine', 'digits']

# 모델 정의 (미리해놓기)
model1 = DecisionTreeRegressor(random_state=seed)
model2 = RandomForestRegressor(random_state=seed)
model3 = GradientBoostingRegressor(random_state=seed)
model4 = XGBRegressor(random_state=seed)

for i, data in enumerate(datasets):
    x = data.data
    y = data.target

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed,
        stratify=y
    )
    
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    
    print("================================", dataset_name[i], "================================")

    #2. 모델 구성
    
    models = [model1, model2, model3, model4]
    for model in models:
        model.fit(x_train, y_train)
        print("==============================", model.__class__.__name__, "==============================")
        print("acc :", model.score(x_test, y_test))
        print(model.feature_importances_)    


