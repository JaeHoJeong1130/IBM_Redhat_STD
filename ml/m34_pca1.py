from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA   # ***새로운 개념*** # # PCA(주성분 분석) 클래스, 데이터 차원 축소 기법

#1. 데이터
datasets = load_iris()
x = datasets['data']
y = datasets.target
print(x.shape, y.shape) # (150, 4) (150,)

# scaler는 pca하기 전에 좋다고 함
scaler = StandardScaler()
x = scaler.fit_transform(x)

pca = PCA(n_components=1)    # n_components : 몇개의 컬럼으로 압축할 것인지 설정 // 1일때 -> (150, 1), 3일때 -> (150, 3) // 낮으면 낮을수록 성능이 떨어진다?
x = pca.fit_transform(x)
print(x)
print(x.shape)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

#2. 모델
model = RandomForestClassifier(random_state=42)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가
results = model.score(x_test, y_test)
print(x.shape, 'model.score :', results)

# 스케일러 전
# (150, 4) model.score : 0.9
# (150, 3) model.score : 0.9
# (150, 2) model.score : 0.9
# (150, 1) model.score : 0.9333333333333333

# 스케일러 후
# (150, 4) model.score : 0.9333333333333333
# (150, 3) model.score : 0.9333333333333333
# (150, 2) model.score : 0.8666666666666667
# (150, 1) model.score : 0.8666666666666667
