import autokeras as ak
import pandas as pd

# 데이터 로드
train_csv = pd.read_csv('./_data/dacon/Thyroid/train.csv', index_col=0)
test_csv = pd.read_csv('./_data/dacon/Thyroid/test.csv', index_col=0)

# x, y 분리
x_train = train_csv.drop(columns=['Cancer'])
y_train = train_csv['Cancer']

model = ak.StructuredDataClassifier(
    max_trials=10,  # 최대 10개의 다른 모델을 탐색
    overwrite=True
)

model.fit(x_train, y_train, epochs=50)

# 테스트 데이터 예측
y_pred = model.predict(test_csv)
