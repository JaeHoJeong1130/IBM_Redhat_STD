from sklearn.datasets import load_breast_cancer

import numpy as np

from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score

from sklearn.cluster import KMeans

import random
seed = 333
random.seed(seed)
np.random.seed(seed)

from sklearn.ensemble import BaggingRegressor, BaggingClassifier, VotingRegressor, VotingClassifier

x, y = load_breast_cancer(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=190, shuffle=True, 
    stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = KMeans(n_clusters=2, init='k-means++',
               n_init=10, random_state=337)

model.fit(x_train, y_train)

results = model.score(x_test, y_test)
print('최종점수 : ', results)

y_pred = model.predict(x_test)

acc = accuracy_score(y_pred, y_test)
f1 = f1_score(y_pred, y_test, average='macro')
print(f'acc {acc}, f1 {f1}')

# acc :  [0.93859649 0.95614035 0.93859649 0.97368421 0.98230088] 
# 평균 acc :  0.9579

# acc :  [0.95604396 0.94505495 0.97802198 0.97802198 0.96703297] 
# 평균 acc :  0.9648

##############################################################################################################################
# 최고 점수(R2): 0.8558312654495239
# 최적 하이퍼파라미터: {'n_estimators': np.float64(447.72609326425464), 'learning_rate': np.float64(0.5), 'max_depth': np.float64(4.02305607935217), 'min_child_weight': np.float64(6.488185583575616), 'gamma': np.float64(1.7391415660889025), 'subsample': np.float64(0.9503640155340242), 'colsample_bytree': np.float64(0.5), 'colsample_bylevel': np.float64(1.0), 'reg_lambda': np.float64(37.571174277487906), 'reg_alpha': np.float64(3.9876653892105356)}

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8113

##################################################### Voting #########################################################################
# 최종점수 :  0.9736842105263158

##################################################### KNN #########################################################################
# 최종점수 :  0.9649122807017544
# acc 0.9649122807017544, f1 0.9619111259605746
