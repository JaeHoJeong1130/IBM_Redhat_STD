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

from sklearn.metrics import accuracy_score, r2_score
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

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

# SMOTE
# 쌤꺼는 imblearn 0.12.4 sklearn 1.6.1
from imblearn.over_sampling import SMOTE
import sklearn as sk
smote = SMOTE(random_state=seed,
              k_neighbors=5,
            #   sampling_strategy='auto', # 디폴트
            #   sampling_strategy=0.75, # 최대값의 75% 지정
            sampling_strategy={0:5000, 2:5000, 1:5000}, # TODO 0~9까지 만들어야함
            # (array([0, 1, 2]), array([50, 53, 53]))
            # n_jobs=-1, # 0.13에서는 삭제됨
              )
x_train, y_train = smote.fit_resample(x_train, y_train)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

xgb = XGBClassifier()
lg = LGBMClassifier()
cat = CatBoostClassifier()

model = VotingClassifier(
    estimators=[('XGB', xgb), ('LG', lg), ('CAT', cat)],
    voting='soft' # 디폴트는 hard
)

model.fit(x_train, y_train)

results = model.score(x_test, y_test)
print('최종점수 : ', results)

# acc :  [0.97222222 0.975      0.97493036 0.97493036 0.97493036] 
# 평균 acc :  0.9744

# acc :  [0.96527778 0.96875    0.98606272 0.97212544 0.98606272] 
# 평균 acc :  0.9757

# 최적의 매개변수 :  XGBRegressor(base_score=None, booster=None, callbacks=None,
#              colsample_bylevel=None, colsample_bynode=None,
#              colsample_bytree=None, device='cuda', early_stopping_rounds=None,
#              enable_categorical=False, eval_metric=None, feature_types=None,
#              feature_weights=None, gamma=None, grow_policy=None,
#              importance_type=None, interaction_constraints=None,
#              learning_rate=0.1, max_bin=None, max_cat_threshold=None,
#              max_cat_to_onehot=None, max_delta_step=None, max_depth=6,
#              max_leaves=None, min_child_weight=None, missing=nan,
#              monotone_constraints=None, multi_strategy=None, n_estimators=500,
#              n_jobs=None, num_parallel_tree=None, ...)
# 최적의 파라미터 :  {'learning_rate': 0.1, 'max_depth': 6, 'n_estimators': 500}
# best_score :  0.8589924097061157
# model.score :  0.8880635499954224
# 걸린 시간 :  141.97 초

# model.score :  0.8880635499954224
# 걸린 시간 :  122.15 초

##############################################################################################################################
# 최고 점수(R2): 0.8745301961898804
# 최적 하이퍼파라미터: {'n_estimators': np.float64(117.19684783541064), 'learning_rate': np.float64(0.18038495999699877), 'max_depth': np.float64(6.045996069150957), 'min_child_weight': np.float64(5.710656003492278), 'gamma': np.float64(0.22451360745242024), 'subsample': np.float64(0.8762860885309013), 'colsample_bytree': np.float64(0.5519040635712813), 'colsample_bylevel': np.float64(1.0), 'reg_lambda': np.float64(73.03202415958128), 'reg_alpha': np.float64(8.648889153829357)}

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8706

##################################################### Voting #########################################################################
# 최종점수 :  0.9861111111111112
