from sklearn.datasets import fetch_california_housing

import numpy as np

from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.model_selection import cross_val_score, cross_val_predict, KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler

from sklearn.metrics import accuracy_score, r2_score
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

import random
seed = 333
random.seed(seed)
np.random.seed(seed)

from sklearn.ensemble import BaggingRegressor, BaggingClassifier, VotingRegressor, VotingClassifier
import pandas as pd
import matplotlib.pyplot as plt

x, y = fetch_california_housing(return_X_y=True)

datasets = fetch_california_housing()
df = pd.DataFrame(datasets.data, columns=datasets.feature_names)

df['target'] = datasets.target

df.boxplot()
plt.show()

# Population만 데이터가 넒게 퍼져있는데 여기에만 로그변환해주면 효과가 있을것이다


exit()




# ========================= log 변환 ===========================
y = np.log1p(y)
# x = np.log1p(x)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=190, shuffle=True, 
    # stratify=y,
)

xgb = XGBRegressor()
lg = LGBMRegressor()
cat = CatBoostRegressor()

model = VotingRegressor(
    estimators=[('XGB', xgb), ('LG', lg), ('CAT', cat)],
    # voting='soft' # 디폴트는 hard
)

model.fit(x_train, y_train)

results = model.score(x_test, y_test)
print('최종점수 : ', results)


# 최고 점수(R2): 0.8358679276132328
# 최적 하이퍼파라미터: {'learning_rate': np.float64(0.0680069886658152), 'max_depth': np.float64(9.492499826709233), 
# 'num_leaves': np.float64(24.532581876056156), 'min_child_samples': np.float64(177.74146321261998), 
# 'min_child_weight': np.float64(17.136580598271063), 'subsample': np.float64(0.6603118204982997), 
# 'colsample_bytree': np.float64(0.8312450521726851), 'max_bin': np.float64(273.3894066462892), 
# 'reg_lambda': np.float64(9.426502212732464), 'reg_alpha': np.float64(0.8783026639713657)}
# Parameters: { "min_child_samples", "num_leaves" } are not used.

#   bst.update(dtrain, iteration=i, fobj=obj)

# 최적 파라미터로 훈련된 최종 모델의 테스트 R2 Score: 0.8514

##################################################### Voting #########################################################################
# 최종점수 :  0.8533001548462601

# 최종점수 :  0.8533971833252891 아무것도 안한거
# 최종점수 :  0.8635356142975465 y만 한거
# 최종점수 :  0.7616655243136835 x만 한거
# 최종점수 :  0.7619681817962484 둘다 한거
