from sklearn.datasets import load_iris

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

x, y = load_iris(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, shuffle=True, random_state=334, train_size=0.8,
    stratify=y
)


import joblib
path = 'c:/study2505/_save/m15_cv_results/'
model = joblib.load(path + 'm15_best_model.joblib')


y_pred = model.predict(x_test)
print('accuracy_score : ', accuracy_score(y_test, y_pred))
