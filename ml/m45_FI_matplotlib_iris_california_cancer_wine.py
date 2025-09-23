#  Iris 데이터셋에 대해 다양한 트리 기반 모델의 성능 및 feature 중요도를 비교

from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

seed = 123
random.seed(seed)
np.random.seed(seed)

#1. 데이터
data1 = load_breast_cancer()
data2 = load_wine()
data3 = load_digits()

datasets = [data1, data2, data3]
dataset_name = ['cancer', 'wine', 'digits']

# 모델 정의 (미리해놓기)
model1 = DecisionTreeClassifier(random_state=seed)
model2 = RandomForestClassifier(random_state=seed)
model3 = GradientBoostingClassifier(random_state=seed)
model4 = XGBClassifier(random_state=seed)

# 모델과 시각화 함수 정의
import matplotlib.pyplot as plt
def plot_feature_importance_datasets(model, data, dataset_name):
    n_features = data.data.shape[1]
    
    plt.figure(figsize=(10, 8))  # 그래프 크기 조정
    plt.barh(np.arange(n_features), model.feature_importances_, align='center')
    plt.yticks(np.arange(n_features), data.feature_names, fontsize=8)  # fontsize를 조정하여 텍스트가 겹치지 않도록
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.ylim(-1, n_features)
    plt.title(f"Feature Importance for {model.__class__.__name__} on {dataset_name} dataset")
    plt.tight_layout()  # 레이아웃 자동 조정
    plt.show()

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
        print("Feature Importance:")
        print(model.feature_importances_)   
        
        plot_feature_importance_datasets(model, data, dataset_name[i])
