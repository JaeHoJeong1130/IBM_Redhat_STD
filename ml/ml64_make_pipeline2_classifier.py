# 이진분류
# 06. cancer
# 07. dacon_당뇨병
# 08. kaggle_bank

# 다중분류
# 09. wine
# 11. digits

##################################################
# 1. 데이터셋
# 2. 스케일러
# 3. 모델

import pandas as pd
import warnings

# 경고 메시지 무시
warnings.filterwarnings('ignore')

# Scikit-Learn 라이브러리
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, MaxAbsScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer, load_wine, load_digits

# 부스팅 모델 라이브러리
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

## ---------------------------------------------------------------------------
## 1. 데이터셋 준비
## ---------------------------------------------------------------------------
# 데이터셋을 관리하기 위한 딕셔너리
datasets = {}

# 1-1. 이진 분류 데이터셋
# (1) cancer
cancer = load_breast_cancer()
datasets['cancer (binary)'] = (pd.DataFrame(cancer.data, columns=cancer.feature_names), pd.Series(cancer.target))

# (2) dacon_당뇨병 (자체 데이터)
# !!! 중요: 'dacon_diabetes.csv' 파일 경로를 확인하고, 타겟 변수 컬럼명을 'Outcome'으로 가정했습니다.
try:
    df_diabetes = pd.read_csv('/home/jjh/Project/_data/dacon/diabetes/new_train.csv') 
    datasets['diabetes (binary)'] = (df_diabetes.drop('Outcome', axis=1), df_diabetes['Outcome'])
except FileNotFoundError:
    print("경고: 'dacon_diabetes.csv' 파일을 찾을 수 없습니다. 해당 데이터셋은 건너뜁니다.")
except KeyError:
    print("경고: 'dacon_diabetes.csv'에 'Outcome' 컬럼이 없습니다. 타겟 컬럼명을 확인해주세요.")


# (3) kaggle_bank (자체 데이터)
# !!! 중요: 'kaggle_bank.csv' 파일 경로를 확인하고, 타겟 변수 컬럼명을 'Exited'로 가정했습니다.
try:
    df_bank = pd.read_csv('/home/jjh/Project/_data/kaggle/bank/train.csv')
    df_bank.columns = df_bank.columns.str.strip()
    # 예시: 범주형 변수를 원-핫 인코딩으로 간단히 처리
    df_bank = pd.get_dummies(df_bank.drop(['CustomerId', 'Surname'], axis=1), drop_first=True)
    datasets['bank (binary)'] = (df_bank.drop('Exited', axis=1), df_bank['Exited'])
except FileNotFoundError:
    print("경고: 'kaggle_bank.csv' 파일을 찾을 수 없습니다. 해당 데이터셋은 건너뜁니다.")
except KeyError:
    print("경고: 'kaggle_bank.csv'에 'Exited' 컬럼이 없습니다. 타겟 컬럼명을 확인해주세요.")

# 1-2. 다중 분류 데이터셋
# (4) wine
wine = load_wine()
datasets['wine (multi)'] = (pd.DataFrame(wine.data, columns=wine.feature_names), pd.Series(wine.target))

# (5) digits
digits = load_digits()
datasets['digits (multi)'] = (pd.DataFrame(digits.data), pd.Series(digits.target))


## ---------------------------------------------------------------------------
## 2. 스케일러 및 모델 정의
## ---------------------------------------------------------------------------

# 스케일러 정의
scalers = {
    'MinMax': MinMaxScaler(),
    'Standard': StandardScaler(),
    'Robust': RobustScaler(),
    'MaxAbs': MaxAbsScaler()
}

# 모델 정의 (실행 속도 및 로그 출력을 위해 기본 파라미터 설정)
# CatBoost는 학습 과정 로그가 길게 출력되므로 verbose=0으로 설정
models = {
    'XGBoost': xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
    'LightGBM': lgb.LGBMClassifier(random_state=42),
    'CatBoost': cb.CatBoostClassifier(random_state=42, verbose=0)
}


## ---------------------------------------------------------------------------
## 3. 파이프라인 및 3중 for문을 이용한 자동화된 학습 및 평가
## ---------------------------------------------------------------------------

# 결과를 저장할 리스트
results = []

# 3중 for문 시작
# Level 1: 데이터셋 반복
for dataset_name, (X, y) in datasets.items():
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Level 2: 스케일러 반복
    for scaler_name, scaler in scalers.items():
        
        # Level 3: 모델 반복
        for model_name, model in models.items():
            
            # 진행 상황 출력
            print(f"Processing ==> Dataset: {dataset_name} | Scaler: {scaler_name} | Model: {model_name}")
            
            # 파이프라인 생성
            pipeline = Pipeline([
                ('scaler', scaler),
                ('model', model)
            ])
            
            # 학습
            pipeline.fit(X_train, y_train)
            
            # 예측
            y_pred = pipeline.predict(X_test)
            
            # 평가 (정확도)
            accuracy = accuracy_score(y_test, y_pred)
            
            # 결과 저장
            results.append({
                'Dataset': dataset_name,
                'Scaler': scaler_name,
                'Model': model_name,
                'Accuracy': f"{accuracy:.4f}" # 소수점 4자리까지 표기
            })

## ---------------------------------------------------------------------------
## 4. 최종 결과 출력
## ---------------------------------------------------------------------------

# 결과 리스트를 보기 좋은 DataFrame으로 변환
results_df = pd.DataFrame(results)

print("\n\n--- 최종 실험 결과 ---")
print(results_df)

# 각 데이터셋별 최고 성능 조합 확인
print("\n\n--- 데이터셋별 최고 성능 조합 ---")
best_results = results_df.loc[results_df.groupby('Dataset')['Accuracy'].idxmax()]
print(best_results)

"""
--- 데이터셋별 최고 성능 조합 ---
              Dataset    Scaler     Model Accuracy
28      bank (binary)  Standard  LightGBM   0.8657
1     cancer (binary)    MinMax  LightGBM   0.9649
14  diabetes (binary)    MinMax  CatBoost   0.7863
50     digits (multi)    MinMax  CatBoost   0.9806
37       wine (multi)    MinMax  LightGBM   1.0000
"""
