# ==============================================
# 1. 라이브러리 로딩 및 환경 정보
# ==============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import BorderlineSMOTE

# ==============================================
# 2. 데이터 로딩
# ==============================================
path = './_data/dacon/Thyroid/'

train = pd.read_csv(path + "train.csv")
test = pd.read_csv(path + "test.csv")

X = train.drop(columns=["ID", "Cancer"])
y = train["Cancer"]
X_test = test.drop(columns=["ID"])

# ==============================================
# 3. 전처리: 범주형 인코딩
# ==============================================
categorical_cols = X.select_dtypes(include='object').columns
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

for col in categorical_cols:
    le = encoders[col]
    X_test[col] = X_test[col].map(lambda s: '<UNK>' if s not in le.classes_ else s)
    le.classes_ = np.append(le.classes_, '<UNK>')
    X_test[col] = le.transform(X_test[col])

# ==============================================
# 4. 중요도 시각화 전용 모델 학습
# ==============================================
X_train_f, X_val_f, y_train_f, y_val_f = train_test_split(X, y, test_size=0.2, stratify=y, random_state=55)
border_smote_f = BorderlineSMOTE(random_state=55, kind='borderline-1')
X_train_res_f, y_train_res_f = border_smote_f.fit_resample(X_train_f, y_train_f)

model_full = XGBClassifier(random_state=55, eval_metric='logloss')
model_full.fit(X_train_res_f, y_train_res_f)

# ==============================================
# 5. Feature Importance 시각화
# ==============================================
importances = model_full.feature_importances_
features = X_train_res_f.columns.tolist()

feature_importance = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
sorted_features = [f[0] for f in feature_importance]
sorted_importances = [f[1] for f in feature_importance]

plt.figure(figsize=(10, 6))
plt.title("Feature Importance (XGBoost - Full Feature Set)")
plt.barh(range(len(sorted_features)), sorted_importances[::-1], align="center")
plt.yticks(range(len(sorted_features)), sorted_features[::-1])
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()

# ==============================================
# 6. 중요도 낮은 feature 제거
# ==============================================
drop_features = ["T3_Result", "Nodule_Size", "Age", "T4_Result", "TSH_Result"]
X = X.drop(columns=drop_features)
X_test_dropped = X_test.drop(columns=drop_features)

# ==============================================
# 7. 모델 학습 (Stacking 앙상블 적용)
# ==============================================
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=55)
border_smote = BorderlineSMOTE(random_state=55, kind='borderline-1')
X_train_res, y_train_res = border_smote.fit_resample(X_train, y_train)

xgb = XGBClassifier(random_state=55, eval_metric='logloss')
lgbm = LGBMClassifier(random_state=55)
cat = CatBoostClassifier(verbose=0, random_state=55, task_type='CPU')

# Stacking 앙상블 적용
stacked_model = StackingClassifier(
    estimators=[('xgb', xgb), ('lgbm', lgbm), ('cat', cat)],
    final_estimator=LogisticRegression(),
    stack_method='auto'
)

stacked_model.fit(X_train_res, y_train_res)

# ==============================================
# 8. Threshold 최적화
# ==============================================
ensemble_val = stacked_model.predict_proba(X_val)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_val, ensemble_val)
f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
best_idx = np.argmax(f1s)
best_threshold = thresholds[best_idx]

print(f"Best Threshold: {best_threshold:.4f}, Best F1 Score: {f1s[best_idx]:.4f}")

# ==============================================
# 9. 테스트셋 예측 및 제출 저장
# ==============================================
ensemble_test = stacked_model.predict_proba(X_test_dropped)[:, 1]
final_pred = (ensemble_test >= best_threshold).astype(int)

submission = pd.read_csv(path + "sample_submission.csv")
submission['Cancer'] = final_pred
submission.to_csv(path + "sample_submission_0602_3.csv", index=False)
