import numpy as np

x = np.array([[15.2], [38.7], [60.3], [82.8], [99.9]])

# x = np.rint(x)
x = np.rint(x).astype(int)

print(x)
# [[ 15.]   # .이 붙는 이유 아직 범주형 데이터 or 정수형 데이터가 아님
#  [ 39.]
#  [ 60.]
#  [ 83.]
#  [100.]]

# [[ 15]    # type을 int로 변환 후
#  [ 39]
#  [ 60]
#  [ 83]
#  [100]]
