import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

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
IGBatch = 8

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

# Found 160 images belonging to 2 classes.
xy_train = train_datagen.flow_from_directory(
    path_train,
    target_size = (200, 200),
    batch_size = 160,
    class_mode = 'binary',
    color_mode = 'grayscale',
    shuffle = True,
    seed = myRand,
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

################################# 이미지 전처리 #############################################
import math
# 2. 모든 데이터를 담을 리스트 초기화
all_x_batches = []
all_y_batches = []

# 3. 전체 데이터 수와 필요한 반복 횟수(steps) 계산
num_total_samples = xy_train.n
steps = math.ceil(num_total_samples / IGBatch)

# 4. 반복문을 통해 제너레이터에서 모든 데이터 추출
from tqdm import tqdm

for i in tqdm(range(steps), desc="데이터 로딩 중"):
    x_batch, y_batch = next(xy_train) # 제너레이터에서 다음 배치 가져오기
    
    # 가져온 배치를 리스트에 추가
    all_x_batches.append(x_batch)
    all_y_batches.append(y_batch)

# 5. 리스트에 담긴 모든 배치를 하나의 Numpy 배열로 합치기
try:
    print("Numpy 배열로 변환 중...")
    all_x = np.concatenate(all_x_batches, axis=0)
    all_y = np.concatenate(all_y_batches, axis=0)
    print("x, y 변환 완료!")
except MemoryError:
    print("\n[오류] 메모리 부족.")

# 6. test에도 똑같이 해준다
all_x_test_batches = []
all_y_test_batches = []

num_total_test_samples = xy_test.n
steps = math.ceil(num_total_test_samples / IGBatch)

for i in tqdm(range(steps), desc="데이터 로딩 중"):
    x_batch, y_batch = next(xy_test) # 제너레이터에서 다음 배치 가져오기
    
    # 가져온 배치를 리스트에 추가
    all_x_test_batches.append(x_batch)
    all_y_test_batches.append(y_batch)
    
try:
    print("Numpy 배열로 변환 중...")
    all_x_test = np.concatenate(all_x_test_batches, axis=0)
    all_y_test = np.concatenate(all_y_test_batches, axis=0)
    print("x, y test 변환 완료!")
except MemoryError:
    print("\n[오류] 메모리 부족.")

#################################  SAVE #############################################
np_path = 'c:/study2505/_data/_save_npy/keras46/brain/'

np.save(np_path + 'x_train.npy', arr = all_x)
np.save(np_path + 'y_train.npy', arr = all_y)

np.save(np_path + 'x_test.npy', arr = all_x_test)
np.save(np_path + 'y_test.npy', arr = all_y_test)

