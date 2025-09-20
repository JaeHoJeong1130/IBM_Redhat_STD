# m34_pca2 copy

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA   
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis    # ***새로운 개념*** LDA는 y가 포함되어 있기 때문에 PCA보다 성능이 좋음, 하지만 과적합 위험이 있음

#1. 데이터
datasets = load_iris()
x = datasets['data']
y = datasets.target
print(x.shape, y.shape) # (150, 4) (150,)

x_train, x_test, y_train, y_test = train_test_split(    # ------------------------------------ train_test_split 위치를 scaler 전으로 올려줌 // 1과 다른 점
    x, y, test_size=0.2, random_state=42, stratify=y
)

# scaler는 pca하기 전에 좋다고 함
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# pca = PCA(n_components=1)    # n_components : 몇개의 컬럼으로 압축할 것인지 설정 // 1일때 -> (150, 1), 3일때 -> (150, 3) // 낮으면 낮을수록 성능이 떨어진다?
lda = LinearDiscriminantAnalysis(n_components=1)    # LDA는 n_components -> (클래스 - 1)이하, 즉 3-1=2
x_train_lda = lda.fit_transform(x_train, y_train)
x_test_lda = lda.transform(x_test)
print(x_train_lda.shape)    # (120, 2)

#2. 모델
model = RandomForestClassifier(random_state=42)

#3. 훈련
model.fit(x_train_lda, y_train)

#4. 평가
results = model.score(x_test_lda, y_test)
print(x.shape, 'model.score :', results)

# n_components=2 ////// (150, 4) model.score : 1.0
# n_components=1 ////// (150, 4) model.score : 1.0
# LDA 쓰기 전 성능 -> (150, 4) model.score : 0.9
