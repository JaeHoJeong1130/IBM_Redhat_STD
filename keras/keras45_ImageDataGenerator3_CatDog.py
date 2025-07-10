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
myBatch = 2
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
IGBatch = 2

###############################################################################
####################### ImageDataGenerator ###################################
train_datagen = ImageDataGenerator(
    rescale = 1./255, # 스케일링
)
test_datagen = ImageDataGenerator(
    rescale = 1./255,
)

path_train = './_data/kaggle/cat_dog/train2/'
path_csv_test = './_data/kaggle/cat_dog/test2/'

xy_train = train_datagen.flow_from_directory(
    path_train,
    target_size = (400, 400),
    batch_size = IGBatch,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = myRand,
)

xy_test = test_datagen.flow_from_directory(
    path_csv_test,
    target_size = (400, 400),
    batch_size = IGBatch,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = myRand,
)

################################# 이미지 전처리 #############################################
# # 2. 모든 데이터를 담을 리스트 초기화
# all_x_batches = []
# all_y_batches = []

# # 3. 전체 데이터 수와 필요한 반복 횟수(steps) 계산
# num_total_samples = xy_train.n
# steps = math.ceil(num_total_samples / IGBatch)

# print(f"총 이미지 수: {num_total_samples}")
# print(f"배치 사이즈: {IGBatch}")
# print(f"총 필요한 배치 수: {steps}")

# # 4. 반복문을 통해 제너레이터에서 모든 데이터 추출
# from tqdm import tqdm

# for i in tqdm(range(steps), desc="데이터 로딩 중"):
#     x_batch, y_batch = next(xy_train) # 제너레이터에서 다음 배치 가져오기
    
#     # 가져온 배치를 리스트에 추가
#     all_x_batches.append(x_batch)
#     all_y_batches.append(y_batch)

# print("모든 배치 로딩 완료!")

# # 5. 리스트에 담긴 모든 배치를 하나의 Numpy 배열로 합치기
# try:
#     print("Numpy 배열로 변환 중...")
#     all_x = np.concatenate(all_x_batches, axis=0)
#     all_y = np.concatenate(all_y_batches, axis=0)
#     print("x, y 변환 완료!")
#     print("all_x shape:", all_x.shape)
#     print("all_y shape:", all_y.shape)
# except MemoryError:
#     print("\n[오류] 메모리 부족.")

# # 6. test에도 똑같이 해준다
# all_x_test_batches = []
# num_total_test_samples = xy_test.n
# steps = math.ceil(num_total_test_samples / IGBatch)

# for i in tqdm(range(steps), desc="데이터 로딩 중"):
#     x_batch, y_batch = next(xy_test) # 제너레이터에서 다음 배치 가져오기
    
#     # 가져온 배치를 리스트에 추가
#     all_x_test_batches.append(x_batch)
    
# try:
#     print("Numpy 배열로 변환 중...")
#     all_x_test = np.concatenate(all_x_test_batches, axis=0)
#     print("test 변환 완료!")
#     print("all_x_test shape:", all_x_test.shape)
# except MemoryError:
#     print("\n[오류] 메모리 부족.")

# #################################  SAVE #############################################
# np_path = 'c:/study2505/_data/_save_npy/'

# np.save(np_path + 'keras44_02_x_train.npy', arr = all_x)
# np.save(np_path + 'keras44_02_y_train.npy', arr = all_y)

# np.save(np_path + 'keras44_02_x_test.npy', arr = all_x_test)

# exit()

#################################  LOAD #############################################
np_path = 'c:/study2505/_data/_save_npy/'

x = np.load(np_path + "keras44_02_x_train.npy")
y = np.load(np_path + "keras44_02_y_train.npy")

x_for_sub = np.load(np_path + "keras44_02_x_test.npy")

###############################################################################
############################### train / test ##################################
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

############################## train / valid ################################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y_train,
)

###############################################################################
################################# Model #######################################

model = Sequential()
model.add(Conv2D(64, (2, 2), padding='same', kernel_initializer='he_normal', 
                 input_shape=(x_train.shape[1], x_train.shape[2], x_train.shape[3])))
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
model.add(MaxPooling2D(pool_size=(2, 2)))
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
model.add(Dense(1, activation = 'sigmoid'))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss = 'binary_crossentropy',
            optimizer = 'adam',
            metrics = ['acc'])

# EarlyStopping
es1 = EarlyStopping(monitor='val_loss', mode='min', patience=40, 
                    restore_best_weights=True, verbose=1)
es2 = EarlyStopping(monitor='val_acc', mode='max', patience=40, 
                    restore_best_weights=True, verbose=1)

# ReduceLROnPlateau: val_loss가 5번 동안 개선되지 않으면 학습률을 50% 감소
lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, verbose=1)


hist = model.fit(
    x_train, y_train,
    epochs=myEpochs,
    batch_size = myBatch,
    verbose=2,
    validation_data=(x_valid, y_valid),
    callbacks=[es1, lr] # 학습률 스케줄러 추가
)

###############################################################################
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)

y_predict = model.predict(x_test)

# accScore = accuracy_score(y_test, y_predict)

print(f"최종 Loss : {results[0]}")
# print(f"최종 Acc : {round(accScore, 8)}")
print("최종 rand : ", myRand)

###############################################################################
################################# 마지막 작업 ###################################
import datetime
date = datetime.datetime.now()
data_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = './_save/keras43_IDG/cat_dog/'
model.save(MWpath + data_str + 'model_weights.h5')

############################### submission 저장 ####################################
Fpath = './_data/kaggle/cat_dog/test2/temp/'
filename = '.csv'
myFilepath = "".join([Fpath, 'sample_submission_', data_str, filename])

submission_csv = pd.read_csv(Fpath + 'sample_submission.csv')

y_submit = model.predict(x_for_sub) # 스케일링된 test_csv 사용
submission_csv['label'] = y_submit

submission_csv.to_csv(myFilepath, index=False)

print(data_str)
