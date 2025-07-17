# https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition/data

import numpy as np
import pandas as pd
import math
import time

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

###############################################################################
################################# 변수 선언 ####################################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 111111
myBatch = 150
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 100
count = 0
IGBatch = 64

###############################################################################
####################### ImageDataGenerator ###################################

#################################  LOAD #############################################
np_path = 'c:/study2505/_data/_save_npy/'

x = np.load(np_path + "keras50_01_x_train.npy")
y = np.load(np_path + "keras50_01_y_train.npy")

x_for_sub = np.load(np_path + "keras50_01_x_test.npy")

######################################################################################
#################################### 데이터 증폭 #######################################
augment_datagen = ImageDataGenerator(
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

augment_size = 16000

# print(x.shape) # (25000, 400, 400, 1)
# print(y.shape) # (25000,)

randidx = np.random.randint(x.shape[0], size = augment_size) # 0~24999

x_augmented = x[randidx].copy() # 원래변수가 절대 변하지 않아야 하는경우에 안전빵으로 copy
y_augmented = y[randidx].copy()

# print(x_augmented)
# print(x_augmented.shape) # (16000, 400, 400, 1)
# print(y_augmented.shape) # (16000,)

xy_augmented = augment_datagen.flow(
    x_augmented,        # x데이터
    y_augmented,        # y데이터 생성
    batch_size = augment_size,
    shuffle = False,
    save_to_dir = 'c:/study2505/_data/_save_img/05_cat_dog'
).next()[0]

