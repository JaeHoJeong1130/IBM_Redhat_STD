import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale = 1./255,       # 스케일링 정규화
    horizontal_flip = True,   # 수평 뒤집기 <- 데이터 증폭 또는 변환
    vertical_flip = True,     # 수직 뒤집기 <- 데이터 증폭 또는 변환
    width_shift_range = 0.1,  # 평행이동 10%
    height_shift_range = 0.1,
    rotation_range = 5,
    zoom_range = 1.2,
    shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    fill_mode = 'nearest'
)

test_datagen = ImageDataGenerator( # 테스트 데이터는 증폭시키지 않는다
    rescale = 1./255,       # 스케일링 정규화
)

path_train = './_data/image/brain/train/'
path_test = './_data/image/brain/test/'

# Found 160 images belonging to 2 classes.
xy_train = train_datagen.flow_from_directory(
    path_train,
    target_size = (200, 200),
    batch_size = 160,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = 190,
)

# Found 120 images belonging to 2 classes.
xy_test = test_datagen.flow_from_directory(
    path_test,
    target_size = (200, 200),
    batch_size = 10,
    class_mode = 'binary',
    color_mode = 'grayscale',
    # shuffle = False, # Default는 False
)

print(xy_train)
# <keras.preprocessing.image.DirectoryIterator object at 0x000002357F9E1280>
print(xy_train[0])
# ( x데이터,
#   y데이터 array([1., 1., 1., 1., 1., 1., 0., 0., 1., 0.] ) 배치 10로 나눈걸 보여주는데, 0은 ad 1은 normal이다.
# 따라서 fit에서 배치사이즈를 정해줄 필요가 없다
print(len(xy_train))
# 16
print(xy_train[0][0].shape)
# (10, 200, 200, 1)
print(xy_train[0][1].shape)
# (10,)


print(type(xy_train))
# <class 'keras.preprocessing.image.DirectoryIterator'>
print(type(xy_train[0]))
# <class 'tuple'> 튜플은 데이터 조작이 안됨
print(type(xy_train[0][0]))
# <class 'numpy.ndarray'>

