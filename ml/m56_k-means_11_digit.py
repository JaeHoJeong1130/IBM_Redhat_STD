from sklearn.datasets import load_digits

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


x, y = load_digits(return_X_y=True)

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

# acc :  [0.97222222 0.975      0.97493036 0.97493036 0.97493036] 
# 평균 acc :  0.9744

# acc :  [0.96527778 0.96875    0.98606272 0.97212544 0.98606272] 
# 평균 acc :  0.9757

##############################################################################################################################
# 최고 점수(R2): 0.8745301961898804
# 최적 하이퍼파라미터: {'n_estimators': np.float64(117.19684783541064), 'learning_rate': np.float64(0.18038495999699877), 'max_depth': np.float64(6.045996069150957), 'min_child_weight': np.float64(5.710656003492278), 'gamma': np.float64(0.22451360745242024), 'subsample': np.float64(0.8762860885309013), 'colsample_bytree': np.float64(0.5519040635712813), 'colsample_bylevel': np.float64(1.0), 'reg_lambda': np.float64(73.03202415958128), 'reg_alpha': np.float64(8.648889153829357)}

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8706

##################################################### Voting #########################################################################
# 최종점수 :  0.9861111111111112

##################################################### KNN #########################################################################
# 최종점수 :  0.9777777777777777
# acc 0.9777777777777777, f1 0.9779202159457008
