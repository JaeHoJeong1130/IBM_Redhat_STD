import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import math
import time

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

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
myB = 32

train_datagen = ImageDataGenerator(
    rescale = 1./255, # 스케일링
)
test_csv_datagen = ImageDataGenerator(
    rescale = 1./255,
)

path_train = './_data/kaggle/cat_dog/train2/'
path_csv_test = './_data/kaggle/cat_dog/test2/'

xy_train = train_datagen.flow_from_directory(
    path_train,
    target_size = (500, 500),
    batch_size = myB,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = myRand,
)

xy_test_csv = test_csv_datagen.flow_from_directory(
    path_csv_test,
    target_size = (500, 500),
    batch_size = myB,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = myRand,
)

# 2. 모든 데이터를 담을 리스트 초기화
all_x_batches = []
all_y_batches = []

# 3. 전체 데이터 수와 필요한 반복 횟수(steps) 계산
num_total_samples = xy_train.n
steps = math.ceil(num_total_samples / myB)

print(f"총 이미지 수: {num_total_samples}")
print(f"배치 사이즈: {myB}")
print(f"총 필요한 배치 수: {steps}")

# 4. 반복문을 통해 제너레이터에서 모든 데이터 추출
# tqdm 라이브러리를 사용하면 진행 상황을 시각적으로 볼 수 있어 유용합니다.
# pip install tqdm
from tqdm import tqdm

for i in tqdm(range(steps), desc="데이터 로딩 중"):
    # 제너레이터에서 다음 배치 가져오기
    x_batch, y_batch = next(xy_train)
    
    # 가져온 배치를 리스트에 추가
    all_x_batches.append(x_batch)
    all_y_batches.append(y_batch)

print("모든 배치 로딩 완료!")

# 5. 리스트에 담긴 모든 배치를 하나의 Numpy 배열로 합치기
# 이 과정에서 메모리 부족 오류가 발생할 확률이 매우 높습니다.
try:
    print("Numpy 배열로 변환 중...")
    all_x = np.concatenate(all_x_batches, axis=0)
    all_y = np.concatenate(all_y_batches, axis=0)
    print("변환 완료!")
    print("all_x shape:", all_x.shape)
    print("all_y shape:", all_y.shape)
except MemoryError:
    print("\n[오류] 메모리가 부족")

np_path = 'c:/study2505/_data/_save_npy/'

np.save(np_path + 'keras44_01_x_train.npy', arr = all_x)
np.save(np_path + 'keras44_01_y_train.npy', arr = all_y)


# ################################  LOAD #############################################
start = time.time()
x_train = np.load(np_path + "keras44_01_x_train.npy")
y_train = np.load(np_path + "keras44_01_y_train.npy")
end = time.time()

print(x_train)
print(y_train[:20])
print(x_train.shape, y_train.shape)
print("불러오기 걸린 시간 : ", round(end - start, 2), "초")


