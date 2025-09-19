from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA   # ***새로운 개념***
import numpy as np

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

for i in range(x.shape[1]): # 특성의 수(4)에 맞게 반복 (1차원, 2차원, 3차원, 4차원)
    pca = PCA(n_components=i+1)    
    x_train_pca = pca.fit_transform(x_train)
    x_test_pca = pca.transform(x_test)

    #2. 모델
    model = RandomForestClassifier(random_state=42)

    #3. 훈련
    model.fit(x_train_pca, y_train)

    #4. 평가
    results = model.score(x_test_pca, y_test)
    print(x_train_pca.shape, 'model.score :', results)

# (120, 1) model.score : 0.8666666666666667
# (120, 2) model.score : 0.9
# (120, 3) model.score : 0.9333333333333333
# (120, 4) model.score : 0.9333333333333333

evr = pca.explained_variance_ratio_ # 설명가능한 변화율
print('evr :', evr) # evr : [0.72677234 0.23066667 0.03781901 0.00474197] <- 각각 주성분 1일때, 2일때, 3일때, 4일때
print('evr_sum :', sum(evr))    # evr_sum : 0.9999999999999998

evr_cumsum = np.cumsum(evr)
print('누적합 :', evr_cumsum)   # 누적합 : [0.72677234 0.95743901 0.99525803 1.        ]

# 시각화
import matplotlib.pyplot as plt
plt.plot(evr_cumsum)
plt.grid()
plt.show()
