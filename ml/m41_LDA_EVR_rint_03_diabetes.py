# m34_pca2 copy

from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.decomposition import PCA   
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis    # ***새로운 개념*** LDA는 y가 포함되어 있기 때문에 PCA보다 성능이 좋음, 하지만 과적합 위험이 있음
import numpy as np

#1. 데이터
# datasets = load_iris()
datasets = load_diabetes()
x = datasets['data']
y = datasets.target
print(x.shape, y.shape) # (442, 10) (442,)
#1. y = y.astype(int)
#1_1. print(y)    # 정수형으로 깔끔하게 출력됨
y_original = y.copy()   # y의 원값도 준비
y = np.rint(y).astype(int)  #2. y를 반올림한 후 정수형으로 변환
#2_1. print(y)
#2_2. print(np.unique(y, return_counts=True))

x_train, x_test, y_train, y_test, y_train_o, y_test_o = train_test_split(    # ------------------------------------ train_test_split 위치를 scaler 전으로 올려줌 // 1과 다른 점
    x, y, y_original, test_size=0.2, random_state=42, 
    # stratify=y
)

# scaler는 pca하기 전에 좋다고 함
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

######################## PCA ########################
# pca = PCA(n_components=10)
# x_trian = pca.fit_transform(x_train)
# pca_EVR = pca.explained_variance_ratio_
# print(np.cumsum(pca_EVR))
# # [0.39688108 0.54467848 0.6698445  0.77093158 0.83676055 0.89611157
# #  0.94814822 0.99151325 0.99907676 1.        ]

lda = LinearDiscriminantAnalysis(n_components=9)    # LDA는 n_components -> (클래스 - 1)이하, 즉 3-1=2
x_train = lda.fit_transform(x_train, y_train)
x_test = lda.transform(x_test)
lda_EVR = lda.explained_variance_ratio_
# print(np.cumsum(lda_EVR))
# [0.28008191 0.40346921 0.50426501 0.59901945 0.69100481 0.77254101
#  0.8425732  0.90756565 0.96000664]

#2. 모델
model = RandomForestRegressor(random_state=42)

#3. 훈련
model.fit(x_train, y_train_o)

#4. 평가
results = model.score(x_test, y_test_o)
print('score :', results)

# n_components=2 ////// (150, 4) model.score : 1.0
# n_components=1 ////// (150, 4) model.score : 1.0
# LDA 쓰기 전 성능 -> (150, 4) model.score : 0.9

# 기본
# score : 0.44146927036843053

# PCA
# score : 0.44146927036843053

# LDA
# score : 0.37251575782776125
