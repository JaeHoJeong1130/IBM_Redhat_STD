from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA   # ***새로운 개념***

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

pca = PCA(n_components=1)    # n_components : 몇개의 컬럼으로 압축할 것인지 설정 // 1일때 -> (150, 1), 3일때 -> (150, 3) // 낮으면 낮을수록 성능이 떨어진다?
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

#2. 모델
model = RandomForestClassifier(random_state=42)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가
results = model.score(x_test, y_test)
print(x.shape, 'model.score :', results)

# (150, 4) model.score : 0.9 <- pca 하기 전

# pca : 4, model.score : 0.9333333333333333
# pca : 3, model.score : 0.9333333333333333
# pca : 2, model.score : 0.9
# pca : 1, model.score : 0.8666666666666667
