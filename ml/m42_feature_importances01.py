#  Iris 데이터셋에 대해 다양한 트리 기반 모델의 성능 및 feature 중요도를 비교

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import random
import numpy as np
from sklearn.model_selection import train_test_split

seed = 42
random.seed(seed)
np.random.seed(seed)

#1. 데이터
x, y = load_iris(return_X_y=True)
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

'''
============ DecisionTreeClassifier ============
acc : 0.8333333333333334
[0.0125     0.03       0.92133357 0.03616643]   # 각 feature가 얼마나 기여를 했는지 명시 /// 값이 클수록 해당 특성이 분류에 많이 기여함을 의미
============ RandomForestClassifier ============
acc : 0.9333333333333333
[0.08860798 0.0214775  0.48716455 0.40274997]
============ GradientBoostingClassifier ============
acc : 0.9666666666666667
[0.00157033 0.02147603 0.82483538 0.15211825]
============ XGBClassifier ============
acc : 0.9333333333333333
[0.02430454 0.02472077 0.7376847  0.21328996]

'''
