
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

import numpy as np
import matplotlib.pyplot as plt

path = 'c:/study2505/_data/image/me/'

img = load_img(path + 'me3.jpg', target_size = (200, 200), color_mode = 'grayscale') # 여기가 추가되었어요


# print(img)
# print(type(img))

# plt.imshow(img)
# plt.show()

arr = img_to_array(img)
print(arr)
print(arr.shape)
print(type(arr))

# 3->4차원
# arr = arr.reshape(1, 100, 100, 3)

img = np.expand_dims(arr, axis = 0) # axis가 1로 차원하나 늘릴 위치
print(img.shape)

np.save(path + "keras47_me.npy", arr = img)
