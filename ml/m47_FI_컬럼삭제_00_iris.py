#  Iris 데이터셋에 대해 다양한 트리 기반 모델의 성능 및 feature 중요도를 비교

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
import random
import numpy as np
import pandas as pd
import xgboost as xgb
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
model = XGBClassifier(random_state=seed)

model.fit(x_train, y_train)
print("============", model.__class__.__name__, "============")
print("acc :", model.score(x_test, y_test)) # acc : 0.9333333333333333
print(model.feature_importances_)

print(np.percentile(model.feature_importances_, 25))   # 0.02461671084165573

percentile = np.percentile(model.feature_importances_, 25)
print(type(percentile))

print(xgb.__version__)  # 2.1.4

col_name = []
for i, fi in enumerate(model.feature_importances_):
    # print(i, fi)
    if fi <= percentile:
        col_name.append(datasets.feature_names[i])    # feature_name = 컬럼명
    else:
        continue
print(col_name) # ['sepal length (cm)']

x = pd.DataFrame(x, columns=datasets.feature_names)
x = x.drop(columns=col_name)    # 25번째 백분위수보다 중요도가 낮은 특성들을 삭제
print(x)
#      sepal width (cm)  petal length (cm)  petal width (cm)
# 0                 3.5                1.4               0.2
# 1                 3.0                1.4               0.2
# 2                 3.2                1.3               0.2
# 3                 3.1                1.5               0.2
# 4                 3.6                1.4               0.2
# ..                ...                ...               ...
# 145               3.0                5.2               2.3
# 146               2.5                5.0               1.9
# 147               3.0                5.2               2.0
# 148               3.4                5.4               2.3
# 149               3.0                5.1               1.8

# 백분위수 이하 중요도 특성 제거는 중요도가 낮은 특성을 제거하는 방식

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=seed,
    stratify=y
)

model.fit(x_train, y_train)
print("acc2 :", model.score(x_test, y_test))    # acc2 : 0.9333333333333333


# File "c:\Study25\ml\m46_FI_컬럼삭제_00_iris.py", line 56, in <module>
#     print(np.percentile(model4.feature_importances_), 25)
#   File "<__array_function__ internals>", line 179, in percentile
# TypeError: _percentile_dispatcher() missing 1 required positional argument: 'q'
# 해결 --> 수치를 percentile안에 포함시키기

# q는 np.percentile 함수에서 "백분위수"를 나타냄. 백분위수는 데이터를 100개의 동일한 부분으로 나누는 값으로, 
# 데이터의 상대적인 위치를 나타냄. 예를 들어, 25번째 백분위수는 데이터를 낮은 값부터 높은 값까지 정렬했을 때 25% 지점에 해당하는 값을 의미함.
