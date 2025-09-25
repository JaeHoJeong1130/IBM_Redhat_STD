### <<37>>

from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split
import random
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, r2_score

# pandas 컬럼명 불일치경고 무시 (x가 pd.dataframe일때 사용)
import warnings
warnings.filterwarnings('ignore', message='X has feature names, but SelectFromModel was fitted without feature names')

seed = 123
random.seed(seed)
np.random.seed(seed)
metric_name = 'logloss'
verbose = 0

# 1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target
print(x.shape, y.shape) # (569, 30) (569,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=seed,
    stratify=y,
)

# 2. 모델
es = xgb.callback.EarlyStopping(
    rounds = 50,
    metric_name = metric_name,  # 회귀 : rmse, rme, rmsle
                                # 다중분류 : mloglos, merror
                                # 이진분류 : logloss, error

    data_name = 'validation_0', # fit에서 eval_set 몇번째 인덱스로 검증할건지 옵션
    # save_best = True,         # 2.x 버전에서 deprecated
)

model = XGBClassifier(
                    n_estimators = 500,
                    max_depth = 6,
                    gamma = 0,
                    min_child_weight = 0,
                    subsample = 0.4,
                    reg_alpha = 0,
                    reg_lambda = 1,
                    random_state=seed,                      
                    
                    eval_metric = metric_name,  # 회귀 : rmse, rme, rmsle
                                                # 다중분류 : mloglos, merror
                                                # 이진분류 : logloss, error
                                                # 2.1.1버전 이후로 사용하는 위치가 fit에서 model로 위치이동
                    
                    callbacks = [es],
                    )
print(f"ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ 그냥 모델훈련 시작 ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ")
model.fit(x_train, y_train,
          eval_set = [(x_test, y_test)],
          verbose = verbose,
          )
print(f"ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ 그냥 모델훈련 끝 ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ")
print("\n")

print("=========", model.__class__.__name__, "========")
print('accuracy_score :', model.score(x_test, y_test))     


'''
선생님 방법
'''
score_dict = model.get_booster().get_score(importance_type='gain')

total = sum(score_dict.values())
print(total)

score_list = [score_dict.get(f"f{i}") / total for i in range(x.shape[1])]
# 첫번째 f는 formatted string으로 줄여서 f_string이라고 부른다
# 두번째 f는 그냥 문자 f
# f{i} = f 더하기 '0' -> f0
# total로 나눠서 정규화됨

print(score_list)
print(len(score_list))  # 30

threshold = np.sort(score_list) # default : 오름차순
print(threshold)    
print("\n")
# [0.02711134 0.06334439 0.09054344 0.14593475 0.14811027 0.15491503
#  0.19117841 0.192735   0.19422045 0.20814745 0.22348596 0.2235644
#  0.2288975  0.27346092 0.35078517 0.39905596 0.40217397 0.40824103
#  0.44619158 0.46563089 0.53932655 0.56412506 0.63004678 0.82462609
#  0.82626367 0.89729935 0.90516049 0.95684713 1.10705435 5.38849068]
# exit()

from sklearn.feature_selection import SelectFromModel

x_train_df = pd.DataFrame(x_train, columns=datasets.feature_names)

for i in threshold:
    # [(중요) 독립적인 훈련을 위해 반복문내에서 es 객체 초기화]
    # 여기서 early stop 객체 정의 안하고 반복문 바깥에서 정의하면 훈련정보(갱신된 logloss, rounds 등)가 누적되기때문에 독립적인 훈련 불가능
    es2 = xgb.callback.EarlyStopping(
    rounds = 50,
    metric_name = metric_name,  # 회귀 : rmse, rme, rmsle
                                # 다중분류 : mloglos, merror
                                # 이진분류 : logloss, error

    data_name = 'validation_0', # fit에서 eval_set 몇번째 인덱스로 검증할건지 옵션
    # save_best = True,         # 2.x 버전에서 deprecated
    )
    
    selection = SelectFromModel(model, threshold=i, prefit=True)
    # threshold가 i값 이상인것을 모두 훈련시킨다.
    # prefit = False : 모델이 아직 학습되지 않았을때, fit 호출에서 훈련한다. (기본값)
    # prefit = True : 이미 학습된 모델을 전달할때, fit 호출하지 않음
    
    select_x_train = selection.transform(x_train)
    select_x_test = selection.transform(x_test)
    # print(select_x_train.shape)
    
    # 선택된 피처가 없으면 해당 threshold 건너뛰기
    if select_x_train.shape[1] == 0:
        print(f"Threshold {i} results in no features. Skipping this threshold.")
        continue  # 피처가 없으면 해당 threshold에 대해 훈련하지 않음
    
    select_model = XGBClassifier(
        n_estimators = 500,
        max_depth = 6,
        gamma = 0,
        min_child_weight = 0,
        subsample = 0.4,
        reg_alpha = 0,
        reg_lambda = 1,
        random_state=seed,                      
        
        eval_metric = metric_name,  # 회귀 : rmse, rme, rmsle
                                    # 다중분류 : mloglos, merror (m은 multi의 약자) 
                                    # 이진분류 : logloss, error
                                    # 2.1.1버전 이후로 사용하는 위치가 fit에서 model로 위치이동
        
        # callbacks = [es2],
    )
    
    # x_train, x_test -> select_x_train, select_x_test
    # print(f"ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ threshold : {i} 훈련 시작 ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ")
    select_model.fit(select_x_train, y_train,
        eval_set=[(select_x_test, y_test)],
        verbose = verbose,
    )
    # print(f"ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ threshold : {i} 훈련 끝 ㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡㅡ")

    select_y_pred = select_model.predict(select_x_test)
    score = accuracy_score(y_test, select_y_pred)
    print('Trech: %.3f, n=%d, acc : %.4f%%' %(i, select_x_train.shape[1], score*100))
    # print("\n\n")
    
    # 선택된 feature들의 이름 출력
    selected_features = x_train_df.columns[selection.get_support()]
    print(f"Selected Features at threshold {i}: {selected_features}")
    
print(f"verbose : {verbose}")


'''
Trech: 0.027, n=8, acc : 97.3684%
Selected Features at threshold 0.027111342176795006: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.063, n=8, acc : 97.3684%
Selected Features at threshold 0.06334438920021057: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.091, n=8, acc : 97.3684%
Selected Features at threshold 0.09054344147443771: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.146, n=8, acc : 97.3684%
Selected Features at threshold 0.14593474566936493: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.148, n=8, acc : 97.3684%
Selected Features at threshold 0.1481102705001831: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.155, n=8, acc : 97.3684%
Selected Features at threshold 0.15491503477096558: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.191, n=8, acc : 97.3684%
Selected Features at threshold 0.19117841124534607: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.193, n=8, acc : 97.3684%
Selected Features at threshold 0.1927350014448166: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.194, n=8, acc : 97.3684%
Selected Features at threshold 0.19422045350074768: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.208, n=8, acc : 97.3684%
Selected Features at threshold 0.20814745128154755: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.223, n=8, acc : 97.3684%
Selected Features at threshold 0.22348596155643463: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.224, n=8, acc : 97.3684%
Selected Features at threshold 0.22356440126895905: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.229, n=8, acc : 97.3684%
Selected Features at threshold 0.22889749705791473: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.273, n=8, acc : 97.3684%
Selected Features at threshold 0.27346092462539673: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.351, n=8, acc : 97.3684%
Selected Features at threshold 0.35078516602516174: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.399, n=8, acc : 97.3684%
Selected Features at threshold 0.39905595779418945: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.402, n=8, acc : 97.3684%
Selected Features at threshold 0.4021739661693573: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.408, n=8, acc : 97.3684%
Selected Features at threshold 0.40824103355407715: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.446, n=8, acc : 97.3684%
Selected Features at threshold 0.44619157910346985: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.466, n=8, acc : 97.3684%
Selected Features at threshold 0.4656308889389038: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.539, n=8, acc : 97.3684%
Selected Features at threshold 0.539326548576355: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.564, n=8, acc : 97.3684%
Selected Features at threshold 0.5641250610351562: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.630, n=8, acc : 97.3684%
Selected Features at threshold 0.6300467848777771: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.825, n=8, acc : 97.3684%
Selected Features at threshold 0.824626088142395: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.826, n=8, acc : 97.3684%
Selected Features at threshold 0.8262636661529541: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.897, n=8, acc : 97.3684%
Selected Features at threshold 0.8972993493080139: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.905, n=8, acc : 97.3684%
Selected Features at threshold 0.9051604866981506: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 0.957, n=8, acc : 97.3684%
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
      dtype='object')
Trech: 1.107, n=8, acc : 97.3684%
Selected Features at threshold 1.107054352760315: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
Trech: 5.388, n=8, acc : 97.3684%
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
verbose : 0

'''  
