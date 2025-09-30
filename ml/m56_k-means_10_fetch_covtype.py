from sklearn.datasets import fetch_covtype

import numpy as np

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, f1_score, r2_score

from sklearn.cluster import KMeans

import random
seed = 333
random.seed(seed)
np.random.seed(seed)

from sklearn.ensemble import BaggingRegressor, BaggingClassifier, VotingRegressor, VotingClassifier


x, y = fetch_covtype(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=334, shuffle=True, 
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

# acc :  [0.95408036 0.95467415 0.9557925  0.9559474  0.95555154] 
# 평균 acc :  0.9552

# acc :  [0.86752652 0.8646221  0.86656914 0.8700114  0.86582545] 
# 평균 acc :  0.8669

# best_score :  0.9128801703453064
# model.score :  0.9235855937004089
# 걸린 시간 :  637.44 초

# model.score :  0.40831804275512695
# 걸린 시간 :  124.02 초


################################################################################
# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8665최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8665

##################################################### Voting #########################################################################
# 최종점수 :  0.8773783809368089

##################################################### KNN #########################################################################
# 최종점수 :  0.9368346772458542
# acc 0.9368346772458542, f1 0.8940101124761928
