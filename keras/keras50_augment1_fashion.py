from tensorflow.keras.datasets import fashion_mnist

import time
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import accuracy_score

from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# y 데이터를 원-핫 인코딩으로 변환
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 스케일링
x_train = x_train/255.
x_test = x_test/255.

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

randidx = np.random.randint(x_train.shape[0], size = augment_size) # 0~59999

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
).next()


x_train = x_train.reshape(60000, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

x_train = np.concatenate((x_train, x_augmented))
y_train = np.concatenate((y_train, y_augmented))

# 3. 모델 구성 (고도화)
model = Sequential()
model.add(Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal', input_shape=(28, 28, 1)))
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

# 5. 훈련
# 하이퍼파라미터
myEpochs = 200 # ES가 있으므로 적당한 에포크 설정
myBatch = 64  # 작은 배치 사이즈가 일반화에 유리할 수 있음

# 훈련 데이터와 검증 데이터를 ImageDataGenerator로부터 생성

myEpochs = 200 # ES가 있으므로 적당한 에포크 설정
myBatch = 64  # 작은 배치 사이즈가 일반화에 유리할 수 있음

start = time.time()
hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    batch_size=myBatch,
    validation_split=0.1,
    verbose=2,
    callbacks=[es, lr_scheduler] # 학습률 스케줄러 추가
)
end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

# 6. 평가 및 예측
results = model.evaluate(x_test, y_test)

print(f"최종 Loss : {results[0]}")
print(f"최종 Accuracy : {round(results[1], 4)}")


# 그냥
# 최종 Loss : 0.18143990635871887
# 최종 Accuracy : 0.9338

# 150.5
# 최종 Loss : 0.18624626100063324
# 최종 Accuracy : 0.9346

# 3번째꺼 주석처리, 127.5


#############################################################################################
# 최종 Loss : 0.2761736512184143
# 최종 Accuracy : 0.9458
