#  Iris 데이터셋에 대해 다양한 트리 기반 모델의 성능 및 feature 중요도를 비교

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import random
import numpy as np
from sklearn.model_selection import train_test_split

seed = 123
random.seed(seed)
np.random.seed(seed)

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target
print(x.shape, y.shape) # (150, 4) (150,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=seed,
    stratify=y
)

#2. 모델 구성
model1 = DecisionTreeClassifier(random_state=seed)
model2 = RandomForestClassifier(random_state=seed)
model3 = GradientBoostingClassifier(random_state=seed)
model4 = XGBClassifier(random_state=seed)

models = [model1, model2, model3, model4]
for model in models:
    model.fit(x_train, y_train)
    print("============", model.__class__.__name__, "============")
    print("acc :", model.score(x_test, y_test))
    print(model.feature_importances_)

import matplotlib.pyplot as plt

# def plot_feature_importance_datasets(model):
#     n_features = datasets.data.shape[1]
#     plt.barh(np.arange(n_features), model.feature_importances_, align='center')
#     plt.yticks(np.arange(n_features), model.feature_importances_)
#     plt.xlabel("feature Importance")
#     plt.ylabel("Feature")
#     plt.ylim(-1, n_features)
#     plt.title(model.__class__.__name__)
   
   
'''
새로운 개념 ↓↓↓↓
'''    
from xgboost.plotting import plot_importance    # plot_importance : XGBoost 모델에서 각 특징의 중요도를 시각화하는 함수
# plot_importance(model)
plot_importance(model, importance_type='gain', 
                title='feature importance [gain]'
                )
# plot_importance(model, importance_type='weight', 
#                 title='feature importance [weight]'
#                 )
# plot_importance(model, importance_type='cover', 
#                 title='feature importance [cover]'
#                 )
'''
weight : 얼마나 자주 split 했나, 통상 frequency
gain : split이(가) 모델의 성능을 얼마나 개선했나 // 통상적으로 gain을 많이 사용함
cover : split하기 위한 sample 수

'''

# plot_feature_importance_datasets(model)
plt.show()
