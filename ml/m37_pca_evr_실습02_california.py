import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA
from xgboost import XGBRegressor
import time
import warnings
warnings.filterwarnings('ignore')

# 1. 데이터 로드
x, y = fetch_california_housing(return_X_y=True)

# 2. train/test 분할
x_train, x_test, y_train, y_test = train_test_split(
    x, y, shuffle=True, random_state=42, test_size=0.2
)

# 3. 스케일링
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 4. PCA 적용 (설정에 따라 n_components 조절 가능)
pca = PCA(n_components=8)  # 또는 6~12, 100% 설명하고 싶으면 x_train.shape[1]
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

# 5. 하이퍼파라미터 설정
parameters = [
    {"n_estimators": [100, 500], "max_depth": [6, 10, 12], "learning_rate": [0.1, 0.01, 0.001]},
    {"max_depth": [6, 8, 10, 12], "learning_rate": [0.1, 0.01, 0.001]},
    {"min_child_weight": [2, 3, 5, 10], "learning_rate": [0.1, 0.01, 0.001]}
]

# 6. 교차검증 설정
n_split = 5
kfold = KFold(n_splits=n_split, shuffle=True, random_state=42)

# 7. 모델 + GridSearchCV
model = GridSearchCV(
    XGBRegressor(), parameters,
    cv=kfold, verbose=1, refit=True, n_jobs=-1
)

# 8. 학습
start = time.time()
model.fit(x_train, y_train)
end = time.time()

# 9. 결과 출력
print('\n✅ 최적의 파라미터 :', model.best_params_)
print('✅ best_score (train CV R2) :', model.best_score_)
print('✅ model.score (test R2) :', model.score(x_test, y_test))

# 10. 예측 및 평가
y_pred = model.predict(x_test)
print('✅ r2_score :', r2_score(y_test, y_pred))
print(f'⏱️ 걸린 시간 : {round(end - start, 2)}초')

#  최적의 파라미터 : {'learning_rate': 0.1, 'max_depth': 6, 'n_estimators': 500}
# ✅ best_score (train CV R2) : 0.7590163959491358
# ✅ model.score (test R2) : 0.7543448779634904
# ✅ r2_score : 0.7543448779634904
# ⏱️ 걸린 시간 : 146.98초
