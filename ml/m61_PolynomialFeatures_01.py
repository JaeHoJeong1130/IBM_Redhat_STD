import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# x = np.arange(8).reshape(4, 2)
# # print(x)
# # [[0 1]
# #  [2 3]
# #  [4 5]
# #  [6 7]]

# pf = PolynomialFeatures(degree=2, ) # include_bias=True
# x_pf = pf.fit_transform(x)
# # print(x_pf)

# 통상적으로
# 선형모델(lr등)에 쓸 경우에는 include_bias=True를 써서 1만 있는 컬럼을 만드는게 좋음
# 왜냐하면 y = wx + b의 bias의 역할을 하기 때문
# 비선형모델 (rf, xgb 등)에 쓸 경우에는 include_bias=False가 좋음

#######################################################################
# x = np.arange(12).reshape(4, 3)
# print(x)

# pf = PolynomialFeatures(degree=2, include_bias=True)
# x_pf = pf.fit_transform(x)
# print(x_pf)

#######################################################################
x = np.arange(12).reshape(4, 3)
# print(x)

pf = PolynomialFeatures(degree=2, include_bias=False,
                        interaction_only=True)
x_pf = pf.fit_transform(x)
print(x_pf)
