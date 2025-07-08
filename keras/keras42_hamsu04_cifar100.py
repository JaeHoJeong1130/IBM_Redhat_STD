import numpy as np
import pandas as pd
import time
import datetime

from tensorflow.keras.datasets import cifar100
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator # 데이터 증강을 위해 추가

# 1. 데이터 로드 및 전처리
(x_train, y_train), (x_test, y_test) = cifar100.load_data()

# print(x_train.shape) # (50000, 32, 32, 3)
# print(y_train.shape) # (50000, 1)

# 데이터 스케일링: 픽셀 값을 -1에서 1 사이로 정규화합니다.
# 이 방법은 BatchNormalization과 함께 사용할 때 효과적입니다.
x_train = (x_train.astype('float32') - 127.5) / 127.5
x_test = (x_test.astype('float32') - 127.5) / 127.5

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

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 128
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

# 2. 모델구성
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input

model = Sequential()
input1 = Input(shape = (x_train.shape[1], x_train.shape[2], x_train.shape[3]))
a1 = Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(input1)
a2 = BatchNormalization()(a1)
a3 = Activation('relu')(a2)
a4 = Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal')(a3)
a5 = BatchNormalization()(a4)
a6 = Activation('relu')(a5)
a7 = MaxPooling2D(pool_size=(2, 2))(a6)
a8 = Dropout(0.25)(a7)

b1 = Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(a8)
b2 = BatchNormalization()(b1)
b3 = Activation('relu')(b2)
b4 = Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal')(b3)
b5 = BatchNormalization()(b4)
b6 = Activation('relu')(b5)
b7 = MaxPooling2D(pool_size=(2, 2))(b6)
b8 = Dropout(0.3)(b7)

c1 = Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(b8)
c2 = BatchNormalization()(c1)
c3 = Activation('relu')(c2)
c4 = Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal')(c3)
c5 = BatchNormalization()(c4)
c6 = Activation('relu')(c5)
c7 = MaxPooling2D(pool_size=(2, 2))(c6)
c8 = Dropout(0.4)(c7)

d1 = Flatten()(c8)
d2 = Dense(128, kernel_initializer='he_normal')(d1)
d3 = BatchNormalization()(d2)
d4 = Activation('relu')(d3)
d5 = Dropout(0.4)(d4)
output1 = Dense(100, activation='softmax')(d5)

model = Model(inputs = input1, outputs = output1)

# model.summary()

# 4. 컴파일 
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['acc'])

# EarlyStopping
es = EarlyStopping(monitor='val_loss', mode='min', patience=20, restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)

# ModelCheckpoint
date = datetime.datetime.now().strftime("%m%d_%H%M")
path = './_save/keras42_cifar100/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k42', date, '_', filename])
mcp = ModelCheckpoint(monitor='val_loss', mode='auto', verbose=1, save_best_only=True, filepath=myFilepath)


# 훈련 데이터와 검증 데이터를 ImageDataGenerator로부터 생성
train_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='training')
validation_generator = datagen.flow(x_train, y_train, batch_size=myBatch, subset='validation')

start = time.time()
hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    batch_size=myBatch,
    verbose=2,
    validation_split=0.2,
    callbacks=[es, mcp, lr_scheduler] # 학습률 스케줄러 추가
)
end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {round(results[1], 4)}")

# 최종 Loss : 1.5292203426361084
# 최종 Accuracy : 0.5868
