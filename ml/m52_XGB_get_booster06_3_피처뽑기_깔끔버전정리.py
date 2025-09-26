from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import SelectFromModel

# 데이터 로드
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

# 데이터 분할
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=123, stratify=y)

# 모델 훈련
model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    gamma=0,
    min_child_weight=0,
    subsample=0.4,
    reg_alpha=0,
    reg_lambda=1,
    random_state=123,
    eval_metric='logloss'
)

# 모델 훈련
model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=0)
# eval_set=[(x_test, y_test)] : 모델을 훈련할 때 사용하는 검증 데이터셋을 설정하는 부분

# 모델의 특성 중요도 계산
score_dict = model.get_booster().get_score(importance_type='gain')

# 중요도의 총합을 기준으로 정규화
total_gain = sum(score_dict.values())
score_list = [score_dict.get(f"f{i}") / total_gain for i in range(x.shape[1])]
# score_dict는 모델에서 각 특성의 중요도를 담고 있는 딕셔너리
# f"f{i}"는 형식화된 문자열 / 예를들어 i=0 -> f0, i=1 -> f1, i=10 -> f10
# score_dict.get(f"f{i}") / total_gain <- 이 부분은 각 특성의 중요도를 정규화하는 과정
# x.shape[1]은 특성(feature)의 개수
threshold = np.sort(score_list)  # 중요도 값 오름차순 정렬

# 선택된 피처들 및 삭제할 피처들
x_train_df = pd.DataFrame(x_train, columns=datasets.feature_names)

# 임계값을 기준으로 피처를 선택하고 모델 훈련
for i in threshold:
    # SelectFromModel을 사용하여 피처 선택
    selection = SelectFromModel(model, threshold=i, prefit=True)
    
    # 선택된 피처들로 변환
    select_x_train = selection.transform(x_train)
    select_x_test = selection.transform(x_test)
    
    # 선택된 피처가 없으면 해당 threshold 건너뛰기 (선택사항)
    if select_x_train.shape[1] == 0:
        print(f"Threshold {i} results in no features. Skipping this threshold.")
        continue
    
    # 선택된 모델 훈련
    select_model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        gamma=0,
        min_child_weight=0,
        subsample=0.4,
        reg_alpha=0,
        reg_lambda=1,
        random_state=123,
        eval_metric='logloss'
    )
    
    select_model.fit(select_x_train, y_train, eval_set=[(select_x_test, y_test)], verbose=0)
    
    select_y_pred = select_model.predict(select_x_test)
    score = accuracy_score(y_test, select_y_pred)
    
    # 선택된 피처 및 삭제할 피처를 구별
    selected_features = []
    removed_features = []

    # score_dict에서 피처 중요도 기준으로 선택된 피처와 삭제할 피처를 구분
    for feature, gain in score_dict.items():
        feature_index = int(feature[1:])  # 'f0', 'f1' 같은 형식에서 숫자만 추출
        feature_name = datasets.feature_names[feature_index]
        
        if gain >= total_gain * i:
            selected_features.append(feature_name)  # 중요도가 threshold 이상인 피처를 선택된 피처로 추가
        else:
            removed_features.append(feature_name)  # 중요도가 threshold 미만인 피처를 삭제할 피처로 추가

    # 출력 형식
    print(f'Trech: {i:.3f}, n={len(selected_features)}, acc: {score*100:.4f}%') # score*100을 하는 이유 정확도를 **백분율(%)**로 표시하기 위해서

    # 삭제할 컬럼 출력
    print('삭제할 컬럼:', end=' ')
    for feature in removed_features:
        print(feature, end=', ')  # 각 피처 사이에 쉼표 추가
    print()  # 줄바꿈 추가

    print('========================================')


