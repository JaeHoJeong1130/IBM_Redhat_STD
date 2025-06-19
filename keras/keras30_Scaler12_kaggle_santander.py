# https://www.kaggle.com/competitions/santander-customer-transaction-prediction

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import AUC

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight

path = './_data/kaggle/santander/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [200000 rows x 201 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [200000 rows x 200 columns]
submission_csv = pd.read_csv(path + 'sample_submission.csv')
##################### 결측치 확인 -> 없음 ######################
# print(train_csv.isnull().sum().sum())
# print(test_csv.isnull().sum().sum())

############################## x, y ############################
# 제거할 컬럼
# deleteCol = []
# train_csv = train_csv.drop(deleteCol, axis = 1)
# test_csv = test_csv.drop(deleteCol, axis = 1)

# x, y 생성
x = train_csv.drop(['target'], axis = 1)
y = train_csv['target']

# print(pd.value_counts(y))
# 0    179902
# 1     20098

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 2048
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 200
count = 0

#################### 1. 초기 분할 (학습+검증용 / 최종 테스트용) #################################
# 기존 코드에서 이 부분이 x_train, x_test, y_train, y_test를 만듭니다.
# 이름을 명확히 하기 위해 x_temp_train, y_temp_train으로 받겠습니다.
x_temp_train, x_test, y_temp_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

#################### 2. 검증 데이터 분할  #####################
x_train_for_smote, x_valid, y_train_for_smote, y_valid = train_test_split(
    x_temp_train, y_temp_train, test_size=0.1, random_state=myRand, shuffle=True,
    stratify=y_temp_train,
)

# 셔플 한번
x_train_final, y_train_final = shuffle(x_train_for_smote, y_train_for_smote, random_state=myRand)

############################## 3. Scaler 적용 ###################################

# scaler = MinMaxScaler()
# scaler = StandardScaler()
scaler = MaxAbsScaler()
# scaler = RobustScaler()

x_train_scaled = scaler.fit_transform(x_train_final)
# 검증 데이터와 테스트 데이터에는 transform만 적용
x_valid_scaled = scaler.transform(x_valid)
x_test_scaled = scaler.transform(x_test)

test_csv_scaled = scaler.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링

############################## 4 클래스 가중치 ###################################
class_weights_values = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_final), # 원본 학습 데이터의 y 사용
    y=y_train_final
)
class_weight_dict = {i: class_weights_values[i] for i in range(len(class_weights_values))}
print(f"계산된 클래스 가중치: {class_weight_dict}")

############################### 5. Model ################################
model = Sequential()
model.add(Dense(64, input_dim = x_train_scaled.shape[1]))
# model.add(BatchNormalization())
model.add(Dropout(0.25))
model.add(Dense(128, activation = 'relu'))
model.add(Dropout(0.25))
model.add(BatchNormalization())
model.add(Dense(64, activation = 'relu'))
model.add(Dropout(0.25))
model.add(BatchNormalization())
model.add(Dense(32, activation = 'relu'))
model.add(Dropout(0.25))
model.add(BatchNormalization())
model.add(Dense(1, activation = 'sigmoid'))

custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
model.compile(loss='binary_crossentropy',
              optimizer=custom_optimizer,
              metrics=['acc', AUC(name='auc')]
              )

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=myPatience, restore_best_weights=True,
                   verbose=1
                   )

######################### mcp 세이브 파일명 만들기 ####################################
from tensorflow.python.keras.callbacks import ModelCheckpoint
import datetime
date = datetime.datetime.now()
# print(date)
# print(type(date))
data_str = date.strftime("%m%d_%H%M")

path = './_save/keras30/12_kaggle_santander/'
filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
myFilepath = "".join([path, 'k30_', data_str, '_', filename])

mcp = ModelCheckpoint(
    monitor = 'val_loss',
    mode = 'auto',
    save_best_only=True,
    filepath = myFilepath
)

################################# 훈련 ##################################
hist = model.fit(x_train_scaled, y_train_final,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 callbacks=[es, mcp],
                 validation_data=(x_valid_scaled, y_valid),
                 class_weight=class_weight_dict # 계산된 클래스 가중치 적용
                )

######################### 마지막 세이브 ####################################
model.save(path + 'last.h5')

######################### 평가, 예측 ####################################
results = model.evaluate(x_test_scaled, y_test)

threshold = 0.5 # 낮출수록 Recall 증가, 높이면 Precision 증가
y_predict = (model.predict(x_test_scaled) > threshold).astype(int)

accScore = accuracy_score(y_test, y_predict)
    
print(f"patience : {myPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 4)}, AUC : {round(results[2], 4)}")
print('rand_state : ', myRand)
print(f"AUC Score (sklearn): {accScore:.4f}")

######################### 파일 맹글기 ###########################
path = './_data/kaggle/santander/'
y_submit_probabilities = model.predict(test_csv_scaled) # 스케일링된 test_csv 사용
y_submit = (y_submit_probabilities > threshold).astype(int)

submission_csv['target'] = y_submit

submission_csv.to_csv(path + 'sample_submission_0605_3.csv', index=False)

