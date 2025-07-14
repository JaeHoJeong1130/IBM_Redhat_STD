from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

augment_size = 100 # 증가시킬 사이즈

datagen = ImageDataGenerator(
    rescale = 1./255,       # 스케일링 정규화
    horizontal_flip = True,   # 수평 뒤집기, 좌우반전 <- 데이터 증폭 또는 변환
    # vertical_flip = True,     # 수직 뒤집기, 상하반전 <- 데이터 증폭 또는 변환
    width_shift_range = 0.1,  # 평행이동 10%
    # height_shift_range = 0.1,
    rotation_range = 5,
    # zoom_range = 1.2,
    # shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    fill_mode = 'nearest'
)

xy_data = datagen.flow(
    np.tile(x_train[0].reshape(28*28), augment_size).reshape(-1, 28, 28, 1),    # x데이터
    np.zeros(augment_size),     # y데이터 생성, 전부 0으로 가득찬 y값
    batch_size = 32,
    shuffle = False,
)#.next()

print(xy_data)              # <keras.preprocessing.image.NumpyArrayIterator object at 0x0000018D0A811DF0>
print(type(xy_data))        # <class 'keras.preprocessing.image.NumpyArrayIterator'>
print(len(xy_data))         # 4
print(xy_data[0][0].shape)  # (32, 28, 28, 1)
print(xy_data[0][1].shape)  # (32,)

print(xy_data[3][0].shape)  # (4, 28, 28, 1)
print(xy_data[3][1].shape)  # (4,)

exit()


# plt.figure(figsize = (7, 7))
# for i in range(49):
#     plt.subplot(7, 7, i + 1)
#     plt.imshow(xy_data[0][0][i], cmap = 'gray')
    
# plt.show()
