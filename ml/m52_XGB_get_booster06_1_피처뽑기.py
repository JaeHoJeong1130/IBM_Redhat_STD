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
'''
여기 다름
'''
feature_names = datasets.feature_names
print(feature_names)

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
                    
                    # callbacks = [es],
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

######################## 정규화 ########################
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
# print(threshold)    
# print("\n")
# [0.02711134 0.06334439 0.09054344 0.14593475 0.14811027 0.15491503
#  0.19117841 0.192735   0.19422045 0.20814745 0.22348596 0.2235644
#  0.2288975  0.27346092 0.35078517 0.39905596 0.40217397 0.40824103
#  0.44619158 0.46563089 0.53932655 0.56412506 0.63004678 0.82462609
#  0.82626367 0.89729935 0.90516049 0.95684713 1.10705435 5.38849068]
# exit()

'''
################### 컬럼명 매칭 ###################
예) f1대신 -> 컬러명 / f2대신 -> 컬럼명 ... f28대신 컬럼명 등등 이렇게
'''

######################################################################
# 아래 방식으로 진행하려고 하는데 너무 굳이임.. 그래서 선생님께서 아래 방식으로 하지 말라고 하심
score_df = pd.DataFrame({
    'feature' : [feature_names[int(f[1:])] for f in score_dict.keys()],
    'gain' : list(score_dict.values())
}).sort_values(by='gain', ascending=True)   # True : 오름차순 / False : 내림차순
print(score_df)
#                     feature      gain
# 6            mean concavity  0.005603
# 29  worst fractal dimension  0.008599
# 17     concave points error  0.017198
# 14         smoothness error  0.022827
# 0               mean radius  0.026605
# 3                 mean area  0.029266
# 19  fractal dimension error  0.030599
# 25        worst compactness  0.032258
# 11            texture error  0.036164
# 18           symmetry error  0.039813
# 8             mean symmetry  0.042429
# 12          perimeter error  0.047259
# 9    mean fractal dimension  0.048303
# 28           worst symmetry  0.049706
# 4           mean smoothness  0.055261
# 5          mean compactness  0.062238
# 10             radius error  0.074677
# 15        compactness error  0.076148
# 23               worst area  0.077187
# 1              mean texture  0.089998
# 16          concavity error  0.095982
# 13               area error  0.109795
# 20             worst radius  0.131863
# 24         worst smoothness  0.163010
# 27     worst concave points  0.172349
# 2            mean perimeter  0.173174
# 7       mean concave points  0.179352
# 21            worst texture  0.183591
# 26          worst concavity  0.183997
# 22          worst perimeter  0.814381
######################################################################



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
    
    '''
    아래 방식으로 하면 될 것 같음!!
    '''
    # 선택된 피처들
    selected_features = x_train_df.columns[selection.get_support()]
    # 선택되지 않은 피처들 (삭제할 컬럼)
    removed_features = x_train_df.columns[~selection.get_support()]
    
    print('Trech: %.3f, n=%d, acc : %.4f%%' %(i, select_x_train.shape[1], score*100))
    print('선택된 컬럼 :', ", ".join(selected_features))
    print('삭제할 컬럼 :', ", ".join(removed_features))
    print('========================================')
    
    '''
    또는 아래와 같이 할 수 있음!!!!
    # 선택된 피처들
    selected_features = []
    removed_features = []

    for feature, gain in score_dict.items():
        feature_index = int(feature[1:])
        feature_name = datasets.feature_names[feature_index]
        
        if gain >= total * i:
            selected_features.append(feature_name)  # 중요도가 threshold 이상인 피처를 선택된 피처로 추가
        else:
            removed_features.append(feature_name)  # 중요도가 threshold 미만인 피처를 삭제할 피처로 추가

    # 출력 형식
    print('Trech: %.3f, n=%d, acc : %.4f%%' % (threshold, len(selected_features), score*100))

    # 삭제할 컬럼을 반복문으로 출력
    print('삭제할 컬럼:', end=' ')  # 한 줄로 이어서 출력하기 위해 'end' 사용
    for feature in removed_features:
        print(feature, end=', ')  # 각 피처 사이에 쉼표 추가
    print()  # 마지막에 줄바꿈 추가

    print('========================================')

    
    '''
    
    # 선택된 피처 이름 출력
    # selected_features = x_train_df.columns[selection.get_support()]
    # print(f'Trech: {i:.3f}, n={select_x_train.shape[1]}, ACC: {score*100:.4f}%')
    # print(f"Selected Features at threshold {i}: {', '.join(selected_features)}")
    # print("\n\n")
    
    # 선택된 feature들의 이름 출력
    # selected_features = x_train_df.columns[selection.get_support()]
    # print(f"Selected Features at threshold {i}: {selected_features}")
    
print(f"verbose : {verbose}")


