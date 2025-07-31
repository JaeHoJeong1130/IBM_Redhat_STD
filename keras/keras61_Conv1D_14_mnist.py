from tensorflow.keras.datasets import mnist

import time
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, MaxPooling2D, BatchNormalization, Activation, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import accuracy_score

from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# y 데이터를 원-핫 인코딩으로 변환
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# 스케일링
x_train = (x_train -127.5) / 127.5
x_test = (x_test - 127.5) / 127.5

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
).next()

# augmented 한거 합치기 위한 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2], 1)
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2], 1)

x_train = np.concatenate((x_train, x_augmented))
y_train = np.concatenate((y_train, y_augmented))

# 리쉐이프
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2] * x_train.shape[3])
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2] * x_test.shape[3])

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Conv1D(filters = 10, kernel_size = 2, 
                 padding = 'same', input_shape = (x_train.shape[1], x_train.shape[2]),
                 activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Conv1D(9, 2, activation='relu'))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(units = 10, activation = 'softmax'))

model.compile(loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['acc'])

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

###################### ES ############################
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
es = EarlyStopping(monitor = 'val_loss', mode = 'min', patience = myPatience, restore_best_weights=True, verbose = 1)

###################### 훈련 ############################

start = time.time()
hist = model.fit(x_train, y_train,
                epochs=myEpochs,
                batch_size=myBatch,
                verbose=2,
                validation_split=0.2,
                callbacks=[es],
                )

end = time.time()

print("걸린시간 : ", round(end - start, 2), "초")

###################### 평가, 예측 ############################
results = model.evaluate(x_test, y_test)
y_predict = (model.predict(x_test))
# y_test와 y_predict를 argmax를 사용하여 최종 예측 클래스로 변환합니다.

print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 8)}")

# patience : 100, myBatch_size : 128, loss : 0.04877582564949989, acc : 0.98750001

# scaler 255
# patience : 100, myBatch_size : 128, loss : 0.042563337832689285, acc : 0.98879999

# scaler 127.5
# patience : 100, myBatch_size : 128, loss : 0.039490025490522385, acc : 0.98949999

# patience : 100, myBatch_size : 128, loss : 0.036940980702638626, acc : 0.98930001

########################################################################################

# patience : 100, myBatch_size : 128, loss : 0.05742458999156952, acc : 0.9896

####################### Conv1D ###############################
# patience : 100, myBatch_size : 128, loss : 0.2108669877052307, acc : 0.97780001
