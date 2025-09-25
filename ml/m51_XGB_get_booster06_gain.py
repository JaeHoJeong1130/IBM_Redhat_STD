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

# print(model.feature_importances_)   

'''
새로운 개념 ↓↓↓↓
'''
# aaa = model.get_booster().get_score(importance_type='weight')
aaa = model.get_booster().get_score(importance_type='gain')
print(aaa)
# weight <- 해당 피처가 모델의 트리 분할에서 사용된 횟수
# {'f0': 121.0, 'f1': 66.0, 'f2': 11.0, 'f3': 3.0, 'f4': 28.0, 'f5': 16.0, 'f6': 25.0, 'f7': 92.0, 'f8': 35.0, 'f9': 18.0, 'f10': 21.0, 
#  'f11': 11.0, 'f12': 7.0, 'f13': 32.0, 'f14': 21.0, 'f15': 13.0, 'f16': 22.0, 'f17': 8.0, 'f18': 23.0, 'f19': 18.0, 'f20': 63.0, 
#  'f21': 35.0, 'f22': 40.0, 'f23': 6.0, 'f24': 18.0, 'f25': 7.0, 'f26': 20.0, 'f27': 60.0, 'f28': 22.0, 'f29': 3.0}
# 이 값들이 frequency

# gain <- 해당 피처가 모델의 성능 향상에 기여한 평균적인 gain 값 // gain을 신뢰하면 됨
# {'f0': 0.09054344147443771, 'f1': 0.44619157910346985, 'f2': 0.9568471312522888, 'f3': 0.22348596155643463, 'f4': 0.20814745128154755, 
#  'f5': 0.39905595779418945, 'f6': 0.027111342176795006, 'f7': 0.824626088142395, 'f8': 0.19422045350074768, 'f9': 0.15491503477096558, 
#  'f10': 0.40824103355407715, 'f11': 0.35078516602516174, 'f12': 0.27346092462539673, 'f13': 0.539326548576355, 'f14': 0.14593474566936493, 
#  'f15': 0.4656308889389038, 'f16': 0.4021739661693573, 'f17': 0.1481102705001831, 'f18': 0.19117841124534607, 'f19': 0.22889749705791473, 
#  'f20': 0.5641250610351562, 'f21': 0.8972993493080139, 'f22': 5.388490676879883, 'f23': 0.6300467848777771, 'f24': 0.8262636661529541, 
#  'f25': 0.1927350014448166, 'f26': 1.107054352760315, 'f27': 0.9051604866981506, 'f28': 0.22356440126895905, 'f29': 0.06334438920021057}

# aaa = {'f0': 0.09054344147443771, 'f1': 0.44619157910346985, 'f2': 0.9568471312522888, 'f3': 0.22348596155643463, 'f4': 0.20814745128154755, 
#  'f5': 0.39905595779418945, 'f6': 0.027111342176795006, 'f7': 0.824626088142395, 'f8': 0.19422045350074768, 'f9': 0.15491503477096558, 
#  'f10': 0.40824103355407715, 'f11': 0.35078516602516174, 'f12': 0.27346092462539673, 'f13': 0.539326548576355, 'f14': 0.14593474566936493, 
#  'f15': 0.4656308889389038, 'f16': 0.4021739661693573, 'f17': 0.1481102705001831, 'f18': 0.19117841124534607, 'f19': 0.22889749705791473, 
#  'f20': 0.5641250610351562, 'f21': 0.8972993493080139, 'f22': 5.388490676879883, 'f23': 0.6300467848777771, 'f24': 0.8262636661529541, 
#  'f25': 0.1927350014448166, 'f26': 1.107054352760315, 'f27': 0.9051604866981506, 'f28': 0.22356440126895905, 'f29': 0.06334438920021057}

'''
첫번째 방법
'''
# bbb = []
# for key, value in aaa.items():
#     bbb.append(value)
# print(bbb)
# exit()

'''
두번째 방법
'''
bbb = model.get_booster().get_score(importance_type='gain')
bbb_model = []
for i in bbb:
    bbb_model.append(bbb[i])
print(bbb_model)
# exit()

# 위를 토대로 threshold 지정 (threshold는 리스트 형태, 위 get_booster는 딕셔너리 형태)

x_train_pd = pd.DataFrame(x_train, columns=datasets.feature_names)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# 훈련 데이터와 테스트 데이터 모두 정규화
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

threshold = np.sort(bbb_model) # default : 오름차순
print(threshold)    
print("\n")
# [0.02711134 0.06334439 0.09054344 0.14593475 0.14811027 0.15491503
#  0.19117841 0.192735   0.19422045 0.20814745 0.22348596 0.2235644
#  0.2288975  0.27346092 0.35078517 0.39905596 0.40217397 0.40824103
#  0.44619158 0.46563089 0.53932655 0.56412506 0.63004678 0.82462609
#  0.82626367 0.89729935 0.90516049 0.95684713 1.10705435 5.38849068]
# exit()

from sklearn.feature_selection import SelectFromModel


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
    
    selection = SelectFromModel(model, threshold='mean', prefit=True)
    # selection = SelectFromModel(model, threshold=i, prefit=True)
    # threshold가 i값 이상인것을 모두 훈련시킨다.
    # prefit = False : 모델이 아직 학습되지 않았을때, fit 호출에서 훈련한다. (기본값)
    # prefit = True : 이미 학습된 모델을 전달할때, fit 호출하지 않음
    
    select_x_train = selection.transform(x_train_scaled)
    select_x_test = selection.transform(x_test_scaled)
    # print(select_x_train.shape)
    
    # 선택된 피처가 없으면 해당 threshold 건너뛰기
    # 만약 threshold 값이 너무 커서 선택할 수 있는 피처가 하나도 없다면, 모델 훈련은 진행되지 않게됨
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
        
        callbacks = [es2],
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
#     selected_features = x_train_pd.columns[selection.get_support()]
#     print(f"Selected Features at threshold {i}: {selected_features}")
    
print(f"verbose : {verbose}")

'''
기본 출력형태
Trech: 0.027, n=8, acc : 97.3684%
Trech: 0.063, n=8, acc : 97.3684%
Trech: 0.091, n=8, acc : 97.3684%
Trech: 0.146, n=8, acc : 97.3684%
Trech: 0.148, n=8, acc : 97.3684%
Trech: 0.155, n=8, acc : 97.3684%
Trech: 0.191, n=8, acc : 97.3684%
Trech: 0.193, n=8, acc : 97.3684%
Trech: 0.194, n=8, acc : 97.3684%
Trech: 0.208, n=8, acc : 97.3684%
Trech: 0.223, n=8, acc : 97.3684%
Trech: 0.224, n=8, acc : 97.3684%
Trech: 0.229, n=8, acc : 97.3684%
Trech: 0.273, n=8, acc : 97.3684%
Trech: 0.351, n=8, acc : 97.3684%
Trech: 0.399, n=8, acc : 97.3684%
Trech: 0.402, n=8, acc : 97.3684%
Trech: 0.408, n=8, acc : 97.3684%
Trech: 0.446, n=8, acc : 97.3684%
Trech: 0.466, n=8, acc : 97.3684%
Trech: 0.539, n=8, acc : 97.3684%
Trech: 0.564, n=8, acc : 97.3684%
Trech: 0.630, n=8, acc : 97.3684%
Trech: 0.825, n=8, acc : 97.3684%
Trech: 0.826, n=8, acc : 97.3684%
Trech: 0.897, n=8, acc : 97.3684%
Trech: 0.905, n=8, acc : 97.3684%
Trech: 0.957, n=8, acc : 97.3684%
Trech: 1.107, n=8, acc : 97.3684%
Trech: 5.388, n=8, acc : 97.3684%
verbose : 0

'''

'''
selected_features = x_train_pd.columns[selection.get_support()]
print(f"Selected Features at threshold {i}: {selected_features}")
사용했을 때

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
Selected Features at threshold 0.9568471312522888: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 1.107, n=8, acc : 97.3684%
Selected Features at threshold 1.107054352760315: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
Trech: 5.388, n=8, acc : 97.3684%
Selected Features at threshold 5.388490676879883: Index(['mean perimeter', 'mean concave points', 'worst texture',
       'worst perimeter', 'worst area', 'worst smoothness', 'worst concavity',
       'worst concave points'],
      dtype='object')
verbose : 0

'''
