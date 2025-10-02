import numpy as np
import matplotlib.pyplot as plt

data = np.random.exponential(scale=10.0, size=1000)

print(data)
print(data.shape)
print(np.min(data), np.max(data))

log_data = np.log1p(data)

np.log(data)
plt.subplot(1, 2, 1)
plt.hist(data, bins=50, color='blue', alpha=0.5)
plt.title("ORIGINAL")

plt.subplot(1, 2, 2)
plt.hist(log_data, bins=50, color='red', alpha=0.5)
plt.title("LOG")

plt.show()
