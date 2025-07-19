import numpy as np

a = np.array(range(1, 11))
timesteps = 5
print(a)

# print(a.shape)

def split_x(dataset, timesteps):
    aaa = []
    for i in range(len(dataset) - timesteps + 1):
        subset = dataset[i : (i+timesteps)]
        aaa.append(subset)
    return np.array(aaa)

bbb = split_x(dataset = a, timesteps = timesteps)
print(bbb)

x = bbb[:, :-1]
y = bbb[:, -1]
print(x)
print(y)
# print(x.shape, y.shape)
