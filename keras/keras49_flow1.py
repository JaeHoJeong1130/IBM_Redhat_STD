# 47 copy

from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

import numpy as np
import matplotlib.pyplot as plt

path = 'c:/study2505/_data/image/me/'

img = load_img(path + 'me2.jpg', target_size = (200, 200), color_mode = 'rgb') # 여기가 추가되었어요


# print(img)
# print(type(img))

# plt.imshow(img)
# plt.show()

arr = img_to_array(img)
# print(arr)
# print(arr.shape)
# print(type(arr))

# 3->4차원
# arr = arr.reshape(1, 100, 100, 3)

img = np.expand_dims(arr, axis = 0) # axis가 1로 차원하나 늘릴 위치
# print(img.shape)

# 저장
# np.save(path + "keras47_me.npy", arr = img)

########################### 요기부터 증폭 #################################

datagen = ImageDataGenerator(
    rescale = 1./255,       # 스케일링 정규화
    horizontal_flip = True,   # 수평 뒤집기, 좌우반전 <- 데이터 증폭 또는 변환
    # vertical_flip = True,     # 수직 뒤집기, 상하반전 <- 데이터 증폭 또는 변환
    width_shift_range = 0.1,  # 평행이동 10%
    height_shift_range = 0.1,
    rotation_range = 5,
    zoom_range = 1.2,
    shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    fill_mode = 'nearest'
)

it = datagen.flow(
    img,
    batch_size = 1,
)

print("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
print(it) # <keras.preprocessing.image.NumpyArrayIterator object at 0x0000018AC29344C0>
print("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")

aa = it.next() # 파이썬 2.0 문법
print(aa)

bb = next(it)
print(bb)

# print(it.next())
# print(it.next())
# print(it.next()) # 원래는 안되는건데 NumpyArrayIterator여기서는 예외로 된다

# exit()

# 증강된 이미지 시각화
fig, ax = plt.subplots(nrows=2, ncols=5, figsize=(15, 6)) # figsize 조정

# ⭐️ ax를 1차원으로 만들어 순차적으로 접근 ⭐️
axes = ax.flatten()

for i in range(10):
    # 제너레이터에서 증강된 이미지 배치(1개)를 가져옴
    batch = next(it)
    
    # ⭐️ 개선: batch의 형태는 (1, 200, 200, 3)이므로, 첫 번째 이미지(batch[0])를 사용
    image_to_show = batch[0]
    
    print(f"{i+1}번째 이미지 형태: {image_to_show.shape}")
    
    # 해당 축(ax)에 이미지를 그림
    axes[i].imshow(image_to_show)
    axes[i].axis('off') # 축 번호 및 눈금 제거

# plt.tight_layout() # 이미지들이 겹치지 않게 레이아웃 조정
plt.show()
