import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# 1. 데이터 로드
x, y = load_breast_cancer(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 2. 개별 모델 정의
models = [
    XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    RandomForestClassifier(),
    CatBoostClassifier(verbose=0),
    LGBMClassifier(verbose=0)
]

############# 3. Out-of-Fold 기반 stacking 준비 #############
n_models = len(models)
n_train = x_train.shape[0]
n_test = x_test.shape[0]
train_meta = np.zeros((n_train, n_models))
test_meta = np.zeros((n_test, n_models))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for i, model in enumerate(models):
    test_fold_preds = []
    print(f"\n[{model.__class__.__name__}]")

    for train_idx, val_idx in skf.split(x_train, y_train):
        x_tr, x_val = x_train[train_idx], x_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model.fit(x_tr, y_tr)
        train_meta[val_idx, i] = model.predict(x_val)
        test_fold_preds.append(model.predict(x_test))

    # 테스트셋 예측 평균 (classification이지만 예측이 0 또는 1로 나와서 가능)
    test_meta[:, i] = np.round(np.mean(test_fold_preds, axis=0))
    
    acc = accuracy_score(y_test, test_meta[:, i])
    print(f"Base 모델 Test Accuracy: {acc:.4f}")

# 4. 최종 meta 모델 학습
meta_model = RandomForestClassifier()
meta_model.fit(train_meta, y_train)
y_pred = meta_model.predict(test_meta)

# 5. 최종 평가
final_acc = accuracy_score(y_test, y_pred)
print(f"\n✅ {meta_model.__class__.__name__} 최종 스태킹 accuracy: {final_acc:.4f}")

# CatBoostClassifier 최종 스태킹 accuracy: 0.9561
# XGBClassifier 최종 스태킹 accuracy: 0.9474
# LGBMClassifier 최종 스태킹 accuracy: 0.9561
# RandomForestClassifier() 최종 스태킹 accuracy: 0.9561
