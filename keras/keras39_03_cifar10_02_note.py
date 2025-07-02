""" 01  최종 Loss : 0.7004809975624084최종 Accuracy : 0.7613
import numpy as np
import pandas as pd
import time
import datetime

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator # 데이터 증강을 위해 추가

# 1. 데이터 로드 및 전처리
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# print(x_train.shape) # (50000, 32, 32, 3)
# print(y_train.shape) # (50000, 1)

# 데이터 스케일링: 픽셀 값을 -1에서 1 사이로 정규화합니다.
# 이 방법은 BatchNormalization과 함께 사용할 때 효과적입니다.
# x_train = (x_train.astype('float32') - 127.5) / 127.5
# x_test = (x_test.astype('float32') - 127.5) / 127.5

# 레이블을 원-핫 인코딩
from tensorflow.keras.utils import to_categorical
# y_train = pd.get_dummies(y_train)
# y_test = pd.get_dummies(y_test)
# keras
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 2. 데이터 증강 (Data Augmentation) 설정
# ImageDataGenerator를 사용하여 훈련 중에 실시간으로 이미지 데이터를 변형합니다.
datagen = ImageDataGenerator(
    rotation_range=10,      # 10도 내에서 랜덤 회전
    width_shift_range=0.1,  # 0.1 비율 내에서 가로 이동
    height_shift_range=0.1, # 0.1 비율 내에서 세로 이동
    horizontal_flip=True,   # 수평 뒤집기
    validation_split=0.2    # 훈련 데이터의 20%를 검증 데이터로 사용
)

# 3. 모델 구성 (고도화)
model = Sequential()
model.add(Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal', input_shape=(32, 32, 3)))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
# model.add(BatchNormalization())
# model.add(Activation('relu'))
# model.add(MaxPooling2D(pool_size=(2, 2)))
# model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))

# model.summary()

# 4. 컴파일 
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

# EarlyStopping
es = EarlyStopping(monitor='val_loss', mode='min', patience=20, restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)

# ModelCheckpoint
date = datetime.datetime.now().strftime("%m%d_%H%M")
path = './_save/keras39_cifar10/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k39_adv_', date, '_', filename])
mcp = ModelCheckpoint(monitor='val_loss', mode='auto', verbose=1, save_best_only=True, filepath=myFilepath)

# 5. 훈련
# 하이퍼파라미터
myEpochs = 200 # ES가 있으므로 적당한 에포크 설정
myBatch = 2048  # 작은 배치 사이즈가 일반화에 유리할 수 있음

# 훈련 데이터와 검증 데이터를 ImageDataGenerator로부터 생성
train_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='training')
validation_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='validation')

start = time.time()
hist = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator), # 한 에포크당 스텝 수
    epochs=myEpochs,
    validation_data=validation_generator,
    validation_steps=len(validation_generator), # 검증 스텝 수
    verbose=2,
    callbacks=[es, mcp, lr_scheduler] # 학습률 스케줄러 추가
)
end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {round(results[1], 4)}")

    
    

"""

""" 02  최종 Loss : 0.5364739298820496 최종 Accuracy : 0.8221
import numpy as np
import pandas as pd
import time
import datetime

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator # 데이터 증강을 위해 추가

# 1. 데이터 로드 및 전처리
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# print(x_train.shape) # (50000, 32, 32, 3)
# print(y_train.shape) # (50000, 1)

# 데이터 스케일링: 픽셀 값을 -1에서 1 사이로 정규화합니다.
# 이 방법은 BatchNormalization과 함께 사용할 때 효과적입니다.
# x_train = (x_train.astype('float32') - 127.5) / 127.5
# x_test = (x_test.astype('float32') - 127.5) / 127.5

# 레이블을 원-핫 인코딩
from tensorflow.keras.utils import to_categorical
# y_train = pd.get_dummies(y_train)
# y_test = pd.get_dummies(y_test)
# keras
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 2. 데이터 증강 (Data Augmentation) 설정
# ImageDataGenerator를 사용하여 훈련 중에 실시간으로 이미지 데이터를 변형합니다.
datagen = ImageDataGenerator(
    rotation_range=10,      # 10도 내에서 랜덤 회전
    width_shift_range=0.1,  # 0.1 비율 내에서 가로 이동
    height_shift_range=0.1, # 0.1 비율 내에서 세로 이동
    horizontal_flip=True,   # 수평 뒤집기
    validation_split=0.2    # 훈련 데이터의 20%를 검증 데이터로 사용
)

# 3. 모델 구성 (고도화)
model = Sequential()
model.add(Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal', input_shape=(32, 32, 3)))
model.add(BatchNormalization())
model.add(Activation('relu')) # Batch Normalization 이후에 활성화 함수를 적용
model.add(Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.3))

model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))

# model.summary()

# 4. 컴파일 
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

# EarlyStopping
es = EarlyStopping(monitor='val_loss', mode='min', patience=20, restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)

# ModelCheckpoint
date = datetime.datetime.now().strftime("%m%d_%H%M")
path = './_save/keras39_cifar10/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k39_adv_', date, '_', filename])
mcp = ModelCheckpoint(monitor='val_loss', mode='auto', verbose=1, save_best_only=True, filepath=myFilepath)

# 5. 훈련
# 하이퍼파라미터
myEpochs = 200 # ES가 있으므로 적당한 에포크 설정
myBatch = 2048  # 작은 배치 사이즈가 일반화에 유리할 수 있음

# 훈련 데이터와 검증 데이터를 ImageDataGenerator로부터 생성
train_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='training')
validation_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='validation')

start = time.time()
hist = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator), # 한 에포크당 스텝 수
    epochs=myEpochs,
    validation_data=validation_generator,
    validation_steps=len(validation_generator), # 검증 스텝 수
    verbose=2,
    callbacks=[es, mcp, lr_scheduler] # 학습률 스케줄러 추가
)
end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {round(results[1], 4)}")

# """
