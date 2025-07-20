import numpy as np

a = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]).T

# 10의 2열의 데이터
# 첫번째와 두번째 컬럼을 x로 잡고
# 두번째 컬럼을 y값으로 잡는다

timesteps = 5
# print(a)

def split_data(dataset, size):
    list = []
    for i in range(len(dataset) - size + 1):
        subset = dataset[i : (i + size)]
        list.append(subset)
    
    return np.array(list)

b = split_data(a, timesteps)

x = b[:, :-1]
y = b[:, -1, 1]
print(x)
print(y)
