import pandas as pd
import warnings
import xgboost as xgb
import lightgbm as lgb
from sklearn.datasets import fetch_california_housing, load_diabetes, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, MaxAbsScaler
from sklearn.pipeline import Pipeline

# 경고 메시지 무시
warnings.filterwarnings('ignore')

## ---------------------------------------------------------------------------
## 1. 데이터셋 준비 (기존과 동일)
## ---------------------------------------------------------------------------
datasets = {
    'California (regr)': {
        'loader': fetch_california_housing,
        'task': 'regression'
    },
    'Diabetes (regr)': {
        'loader': load_diabetes,
        'task': 'regression'
    },
    'Cancer (class)': {
        'loader': load_breast_cancer,
        'task': 'classification'
    },
    'Digits (class)': {
        'loader': load_digits,
        'task': 'classification'
    }
}

## ---------------------------------------------------------------------------
## 2. 스케일러 및 하이퍼파라미터 정의 (수정)
## ---------------------------------------------------------------------------
# 스케일러 정의
scalers = {
    'MinMax': MinMaxScaler(),
    'Standard': StandardScaler(),
    'Robust': RobustScaler(),
    'MaxAbs': MaxAbsScaler()
}

# ⭐️ 2-1. XGBoost용 하이퍼파라미터 (회귀)
# 파이프라인 접두사를 'model__'로 통일
xgb_params = {
    'model__n_estimators': [100, 200, 300],
    'model__learning_rate': [0.01, 0.05, 0.1],
    'model__max_depth': [3, 5, 7],
    'model__subsample': [0.8, 1.0],
    'model__colsample_bytree': [0.8, 1.0]
}

# ⭐️ 2-2. LightGBM용 하이퍼파라미터 (분류)
# 파이프라인 접두사를 'model__'로 통일
lgbm_params = {
    'model__n_estimators': [100, 200, 300],
    'model__learning_rate': [0.01, 0.05, 0.1],
    'model__num_leaves': [31, 50, 70],
    'model__max_depth': [5, 7, 10],
    'model__subsample': [0.8, 1.0],
    'model__colsample_bytree': [0.8, 1.0]
}


## ---------------------------------------------------------------------------
## 3. 파이프라인 및 중첩 for문을 이용한 자동화된 탐색 및 평가 (수정)
## ---------------------------------------------------------------------------
all_results = []

# Level 1: 데이터셋 반복
for dataset_name, info in datasets.items():
    print(f"\n========== Dataset: {dataset_name} Processing Start ==========")
    data = info['loader']()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ⭐️ 3-1. 작업 유형에 따라 모델과 파라미터 동적 선택
    if info['task'] == 'regression':
        model = xgb.XGBRegressor(random_state=42, eval_metric='rmse')
        parameters = xgb_params
        scoring = 'r2'
        model_name = 'XGBoost'
    else: # classification
        model = lgb.LGBMClassifier(random_state=42)
        parameters = lgbm_params
        scoring = 'accuracy'
        model_name = 'LightGBM'

    # Level 2: 스케일러 반복
    for scaler_name, scaler in scalers.items():
        print(f"  -> Model: {model_name} | Scaler: {scaler_name} | Task: {info['task']}")

        # ⭐️ 3-2. 파이프라인 모델 이름 변경 ('rf' -> 'model')
        pipeline = Pipeline([
            ('scaler', scaler),
            ('model', model) # 모델 단계 이름을 'model'로 통일
        ])

        grid_search = GridSearchCV(pipeline, parameters, cv=3, scoring=scoring, n_jobs=-1, verbose=0) # cv=3으로 조정하여 시간 단축
        grid_search.fit(X_train, y_train)

        test_score = grid_search.score(X_test, y_test)

        all_results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Scaler': scaler_name,
            'Test Score': f"{test_score:.4f}",
            'Metric': scoring.upper(),
            'Best Params': grid_search.best_params_
        })

## ---------------------------------------------------------------------------
## 4. 최종 결과 출력 (수정)
## ---------------------------------------------------------------------------
results_df = pd.DataFrame(all_results)
print("\n\n" + "="*50)
print("          <<< 전체 실험 상세 결과 >>>")
print("="*50)
print(results_df)

best_results_idx = results_df.groupby('Dataset')['Test Score'].idxmax()
best_results_df = results_df.loc[best_results_idx].sort_values(by='Dataset')

print("\n\n" + "="*50)
print("     ✨ <<< 데이터셋별 최고 성능 조합 (Test Score 기준) >>> ✨")
print("="*50)
# 최고 성능 결과에 Model 컬럼 추가
print(best_results_df[['Dataset', 'Model', 'Scaler', 'Test Score', 'Metric', 'Best Params']])
