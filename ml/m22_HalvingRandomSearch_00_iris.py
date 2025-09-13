from sklearn.datasets import load_iris

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBClassifier

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, HalvingRandomSearchCV

x, y = load_iris(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, shuffle=True, random_state=334, train_size=0.8,
    stratify=y
)

n_split = 5
kfold = StratifiedKFold(n_splits= n_split, shuffle=True, random_state=42)

parameters = [
    {"n_estimators":[100, 500], "max_depth":[6, 10, 12],
     "learning_rate":[0.1, 0.01, 0.001]},
    {"max_depth":[6, 8, 10, 12], "learning_rate":[0.1, 0.01, 0.001]},
    {"min_child_weight":[2, 3, 5, 10], "learning_rate":[0.1, 0.01, 0.001]}
]

# 모델
# 10번씩 * 5 + 1
xgb = XGBClassifier()
model = HalvingRandomSearchCV(xgb, parameters, cv=kfold,
                     verbose=1,
                     refit=True, # 여기서 +1번 돈다
                     n_jobs=6,
                     random_state=333,
                     factor=3,                  # 배수 : min_resources * factor
                                                # n_candidates / factor
                     min_resources=30,          # 1 iter 때의 최소 훈련 행의 개수
                     max_resources=x_train.shape[0],         # 데이터 행의 개수(n_samples)
                     )

# 3. 훈련
import time
start = time.time()
model.fit(x_train, y_train)
end = time.time()

print('최적의 매개변수 : ', model.best_estimator_)
print('최적의 파라미터 : ', model.best_params_)


# 4. 평가, 예측
print('best_score : ', model.best_score_)
print('model.score : ', model.score(x_test, y_test))

y_pred = model.predict(x_test)
print('accuracy_score : ', accuracy_score(y_test, y_pred))

y_pred_best = model.best_estimator_.predict(x_test)
print('best_acc_score : ', accuracy_score(y_test, y_pred_best))

print('걸린 시간 : ', round(end - start, 2), '초')


# best_score :  0.9222222222222222
# model.score :  0.9666666666666667
# accuracy_score :  0.9666666666666667
# best_acc_score :  0.9666666666666667
# 걸린 시간 :  1.57 초
