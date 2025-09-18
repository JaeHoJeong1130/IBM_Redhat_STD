import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

#1. 데이터
datasets = load_iris()
print(datasets.feature_names)   # 특성 이름 출력 (꽃받침/꽃잎 길이, 넓이)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

x = datasets['data']
y = datasets.target

df = pd.DataFrame(x, columns=datasets.feature_names)    # x 데이터를 feature 이름으로 DataFrame 생성
# print(df)
df['target'] = y    # 타겟 데이터를 'target' 컬럼으로 추가
print(df)   # [150 rows x 5 columns]

print('=============== 상관계수 히트맵 짜잔 ===============')
print(df.corr())    # 데이터 간 상관계수 출력 (특성들 간의 선형 관계 확인)
'''
=============== 상관계수 히트맵 짜잔 ===============
                   sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)    target
sepal length (cm)           1.000000         -0.117570           0.871754          0.817941  0.782561
sepal width (cm)           -0.117570          1.000000          -0.428440         -0.366126 -0.426658
petal length (cm)           0.871754         -0.428440           1.000000          0.962865  0.949035
petal width (cm)            0.817941         -0.366126           0.962865          1.000000  0.956547
target                      0.782561         -0.426658           0.949035          0.956547  1.000000

'''

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True) # 상관계수 히트맵 그리기 (정사각형 셀, 숫자 표시, colorbar 표시)

plt.show()
