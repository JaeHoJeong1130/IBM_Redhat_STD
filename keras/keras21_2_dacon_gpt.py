import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. 데이터 불러오기
path = './_data/dacon/diabetes/'

train_df = pd.read_csv(path + 'train.csv')
test_df = pd.read_csv(path + 'test.csv')
submission = pd.read_csv(path + 'sample_submission.csv')

# 2. 특징, 타깃 분리
X = train_df.drop(columns=['Outcome', 'ID'])
y = train_df['Outcome']
test_ids = test_df['ID']
X_test = test_df.drop(columns=['ID'])

# 3. 0으로 되어 있는 비정상값 -> 결측치로 처리할 컬럼
columns_with_invalid_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in columns_with_invalid_zeros:
    X[col].replace(0, np.nan, inplace=True)
    X_test[col].replace(0, np.nan, inplace=True)

# 4. 결측치 평균 대체
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

# 5. 스케일링
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_test = scaler.transform(X_test)

# 6. 모델 훈련
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 7. 예측 수행
predictions = model.predict(X_test)

# 8. 제출 파일 생성
submission['Outcome'] = predictions
submission.to_csv(path + 'gpt_4.csv', index=False)
