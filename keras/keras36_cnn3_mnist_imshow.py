import numpy as np
from tensorflow.keras.datasets import mnist
import pandas as pd
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = mnist.load_data()

aaa = 5


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

ax1.imshow(x_train[aaa], 'gray')
ax1.set_title(f'Original Image (y_train: {y_train[aaa]})')
print(x_train[0])

# 스케일링

# x_train_scaled = x_train/255.
# x_test_scaled = x_test/255.

x_train_scaled = (x_train - 127.5) / 127.5
x_test_scaled = (x_test - 127.5) / 127.5

# 렐루
x_train_scaled[x_train_scaled < 0] = 0
x_test_scaled[x_test_scaled < 0] = 0

ax2.imshow(x_train_scaled[aaa], 'gray')
ax2.set_title(f'Scaled & Clipped Image (y_train: {y_train[aaa]})')

plt.show()
