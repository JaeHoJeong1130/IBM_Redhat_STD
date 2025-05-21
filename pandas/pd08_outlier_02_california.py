import numpy as np
import random
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb

# --- 1. 데이터 준비 및 전처리 (기존과 동일) ---
# 시드 고정
seed = 333
random.seed(seed)
np.random.seed(seed)

# 데이터 로드
x, y = fetch_california_housing(return_X_y=True)

# 데이터 분할
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=190, shuffle=True
)

# --- 2. 이상치 제거 전 모델 성능 확인 (Baseline) ---
# 스케일러를 복사하여 원본 데이터 보존
scaler_orig = MinMaxScaler()
x_train_orig_scaled = scaler_orig.fit_transform(x_train)
x_test_orig_scaled = scaler_orig.transform(x_test)

model_orig = xgb.XGBRegressor(random_state=42, n_estimators=1000, eval_metric='rmse')
model_orig.fit(x_train_orig_scaled, y_train)

y_pred_orig = model_orig.predict(x_test_orig_scaled)
r2_orig = r2_score(y_test, y_pred_orig)
rmse_orig = np.sqrt(mean_squared_error(y_test, y_pred_orig))

print("========== [ 1. 이상치 제거 전 Baseline 성능 ] ==========")
print(f"R2 Score: {r2_orig}")
print(f"RMSE: {rmse_orig}\n")

# --- 3. 이상치 탐지 및 제거 함수 정의 ---
def remove_outliers(X, y, q1_percent=25, q3_percent=75, iqr_multiplier=1.5):
    """
    IQR 방식을 사용하여 각 특성(column)의 이상치를 포함하는 행(row)을 제거합니다.
    
    :param X: 특성 데이터 (numpy array)
    :param y: 타겟 데이터 (numpy array)
    :param iqr_multiplier: IQR에 곱할 값 (기본값 1.5)
    :return: 이상치가 제거된 X_clean, y_clean
    """
    outlier_indices = []
    
    # 각 특성(column)에 대해 이상치 인덱스 탐색
    for i in range(X.shape[1]):
        column_data = X[:, i]
        quartile_1, quartile_3 = np.percentile(column_data, [q1_percent, q3_percent])
        iqr = quartile_3 - quartile_1
        
        lower_bound = quartile_1 - (iqr * iqr_multiplier)
        upper_bound = quartile_3 + (iqr * iqr_multiplier)
        
        # 해당 열에서 이상치인 데이터의 인덱스를 찾음
        feature_outlier_loc = np.where((column_data < lower_bound) | (column_data > upper_bound))[0]
        outlier_indices.extend(feature_outlier_loc)
        
    # 여러 특성에서 이상치가 중복으로 탐지될 수 있으므로, 고유한 인덱스만 추출
    unique_outlier_indices = np.unique(outlier_indices)
    
    # 이상치를 포함하는 행(row)을 X와 y에서 모두 제거
    X_clean = np.delete(X, unique_outlier_indices, axis=0)
    y_clean = np.delete(y, unique_outlier_indices, axis=0)
    
    print(f"총 {X.shape[0]}개의 샘플 중 {len(unique_outlier_indices)}개의 이상치 포함 샘플을 제거했습니다.")
    print(f"제거 후 샘플 수: {X_clean.shape[0]}")
    
    return X_clean, y_clean

# --- 4. 훈련 데이터에서 이상치 제거 실행 ---
print("========== [ 2. 훈련 데이터 이상치 제거 과정 ] ==========")
x_train_clean, y_train_clean = remove_outliers(x_train, y_train, iqr_multiplier=1.5)
print("")

# --- 5. 이상치 제거 후 데이터로 모델 재학습 및 평가 ---
scaler_clean = MinMaxScaler()
x_train_clean_scaled = scaler_clean.fit_transform(x_train_clean)
# 테스트 데이터는 "제거 후" 데이터로 학습한 스케일러를 그대로 사용
x_test_scaled = scaler_clean.transform(x_test) 

model_clean = xgb.XGBRegressor(random_state=42, n_estimators=1000, eval_metric='rmse')
model_clean.fit(x_train_clean_scaled, y_train_clean)

y_pred_clean = model_clean.predict(x_test_scaled)
r2_clean = r2_score(y_test, y_pred_clean)
rmse_clean = np.sqrt(mean_squared_error(y_test, y_pred_clean))

print("========== [ 3. 이상치 제거 후 모델 성능 ] ==========")
print(f"R2 Score: {r2_clean}")
print(f"RMSE: {rmse_clean}\n")


# --- 6. 성능 비교 ---
print("="*25 + " 최종 비교 " + "="*25)
print(f"제거 전 R2: {r2_orig:.4f} -> 제거 후 R2: {r2_clean:.4f}")
print(f"제거 전 RMSE: {rmse_orig:.4f} -> 제거 후 RMSE: {rmse_clean:.4f}")

change_r2 = ((r2_clean - r2_orig) / r2_orig) * 100
change_rmse = ((rmse_clean - rmse_orig) / rmse_orig) * 100

print(f"R2 Score 변화: {change_r2:+.2f}%")
print(f"RMSE 변화: {change_rmse:+.2f}% (값이 낮을수록 좋음)")
print("="*60)
