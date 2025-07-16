from tensorflow.keras.datasets import mnist

import time
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import accuracy_score

from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# y 데이터를 원-핫 인코딩으로 변환
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 스케일링
x_train = (x_train - 200.5) / 127.5
x_test = (x_test - 200.5) / 127.5

datagen = ImageDataGenerator(
    # rescale = 1./255,       # 스케일링 정규화
    horizontal_flip = True,   # 수평 뒤집기, 좌우반전 <- 데이터 증폭 또는 변환
    # vertical_flip = True,     # 수직 뒤집기, 상하반전 <- 데이터 증폭 또는 변환
    width_shift_range = 0.1,  # 평행이동 10%
    # height_shift_range = 0.1,
    rotation_range = 15,
    # zoom_range = 1.2,
    # shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    # fill_mode = 'nearest'
)

augment_size = 40000

randidx = np.random.randint(x_train.shape[0], size = augment_size) # 1~59999

x_augmented = x_train[randidx].copy() # 원래변수가 절대 변하지 않아야 하는경우에 안전빵으로 copy
y_augmented = y_train[randidx].copy()

# print(x_augmented)
# print(x_augmented.shape) # (40000, 28, 28)
# print(y_augmented.shape) # (40000,)

x_augmented = x_augmented.reshape(x_augmented.shape[0],
                                  x_augmented.shape[1],
                                  x_augmented.shape[2],
                                  1, )

xy_augmented = datagen.flow(
    x_augmented,        # x데이터
    y_augmented,        # y데이터 생성, 전부 0으로 가득찬 y값
    batch_size = augment_size,
    shuffle = False,
    save_to_dir = 'c:/study2505/_data/_save_img/02_mnist'
).next()[0]


x_train = x_train.reshape(60000, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

x_train = np.concatenate((x_train, x_augmented))
y_train = np.concatenate((y_train, y_augmented))


