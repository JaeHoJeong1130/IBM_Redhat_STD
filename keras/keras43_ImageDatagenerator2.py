import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

train_datagen = ImageDataGenerator(
    rescale = 1./255,       # 스케일링 정규화
    # horizontal_flip = True,   # 수평 뒤집기 <- 데이터 증폭 또는 변환
    # vertical_flip = True,     # 수직 뒤집기 <- 데이터 증폭 또는 변환
    # width_shift_range = 0.1,  # 평행이동 10%
    # height_shift_range = 0.1,
    # rotation_range = 5,
    # zoom_range = 1.2,
    # shear_range = 0.7, # 좌표 하나를 고정, 다른 몇개의 좌표를 이동시키는 변환(찌부)
    # fill_mode = 'nearest'
)

test_datagen = ImageDataGenerator( # 테스트 데이터는 증폭시키지 않는다
    rescale = 1./255,       # 스케일링 정규화
)

path_train = './_data/image/brain/train/'
path_test = './_data/image/brain/test/'

rand = 1
Acc = 0.

# while Acc < 0.95:
    
# Found 160 images belonging to 2 classes.
xy_train = train_datagen.flow_from_directory(
    path_train,
    target_size = (200, 200),
    batch_size = 160,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = rand,
)

# Found 120 images belonging to 2 classes.
xy_test = test_datagen.flow_from_directory(
    path_test,
    target_size = (200, 200),
    batch_size = 160,
    class_mode = 'binary',
    color_mode = 'grayscale',
    # shuffle = False, # Default는 False
)

x_train = xy_train[0][0]
y_train = xy_train[0][1]

x_test = xy_test[0][0]
y_test = xy_test[0][1]

# import numpy as np
# from tensorflow.keras.datasets import fashion_mnist
# import pandas as pd
# import matplotlib.pyplot as plt

# aaa = 2

# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# ax1.imshow(x_train[aaa], 'gray')
# ax1.set_title(f'Original Image (y_train: {y_train[aaa]})')

# # # 스케일링
# # x_train_scaled = (x_train - 127.5) / 127.5
# # x_test_scaled = (x_test - 127.5) / 127.5

# ax2.imshow(x_test[aaa], 'gray')
# ax2.set_title(f'Scaled & Clipped Image (x_test: {y_train[aaa]})')

# plt.show()

# exit()


# print(x_train.shape, y_train.shape) # (10, 200, 200, 1) (10,)
# print(x_test.shape, y_test.shape) # (10, 200, 200, 1) (10,)

model = Sequential()
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal', input_shape=(200, 200, 1)))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(128, (2, 2), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.4))

# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
# model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(1))

# 컴파일
model.compile(loss = 'mse',
            optimizer = 'adam',
            metrics = ['acc'])

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
# myBatch = 128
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

# EarlyStopping
es1 = EarlyStopping(monitor='val_loss', mode='min', patience=20, restore_best_weights=True, verbose=1)
es2 = EarlyStopping(monitor='val_acc', mode='max', patience=20, restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)


hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    # batch_size=myBatch,
    verbose=2,
    validation_split = 0.2,
    callbacks=[es1] # 학습률 스케줄러 추가
)

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

Acc = np.round(results[1], 4)

# rand = rand + 1
# print("rand : ", rand)
# print(f"Loss : {results[0]}")
# print(f"Accuracy : {round(results[1], 4)}")

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {Acc}")
print("최종 rand : ", rand)


# 최종 Loss : 0.13716794550418854
# 최종 Accuracy : 0.9

# 최종 Loss : 0.07979504764080048
# 최종 Accuracy : 0.9

# rand :  1
# Loss : 0.08347652107477188
# Accuracy : 1.0
# 최종 Loss : 0.08347652107477188
# 최종 Accuracy : 1.0
# 최종 rand : 1

# 최종 Loss : 0.08124736696481705
# 최종 Accuracy : 1.0
# 최종 rand :  1
