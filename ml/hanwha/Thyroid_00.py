import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from tensorflow_addons.metrics import F1Score

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from sklearn.utils import shuffle
from sklearn.utils.class_weight import compute_class_weight

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 512
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 300
lrPatience = 250
count = 0

path = 'c:/study2505/_data/dacon/Thyroid/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [87159 rows x 15 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [46204 rows x 14 columns]
submission_csv = pd.read_csv(path + 'sample_submission.csv')

##################### 결측치 확인 -> 없음 ######################
# print(train_csv.isnull().sum().sum())
# print(test_csv.isnull().sum().sum())

##################### LabelEncoding ######################
le = LabelEncoder()
train_csv['Gender'] = le.fit_transform(train_csv['Gender'])
train_csv['Country'] = le.fit_transform(train_csv['Country'])
train_csv['Race'] = le.fit_transform(train_csv['Race'])
train_csv['Family_Background'] = le.fit_transform(train_csv['Family_Background'])
train_csv['Radiation_History'] = le.fit_transform(train_csv['Radiation_History'])
train_csv['Iodine_Deficiency'] = le.fit_transform(train_csv['Iodine_Deficiency'])
train_csv['Smoke'] = le.fit_transform(train_csv['Smoke'])
train_csv['Weight_Risk'] = le.fit_transform(train_csv['Weight_Risk'])
train_csv['Diabetes'] = le.fit_transform(train_csv['Diabetes'])

test_csv['Gender'] = le.fit_transform(test_csv['Gender'])
test_csv['Country'] = le.fit_transform(test_csv['Country'])
test_csv['Race'] = le.fit_transform(test_csv['Race'])
test_csv['Family_Background'] = le.fit_transform(test_csv['Family_Background'])
test_csv['Radiation_History'] = le.fit_transform(test_csv['Radiation_History'])
test_csv['Iodine_Deficiency'] = le.fit_transform(test_csv['Iodine_Deficiency'])
test_csv['Smoke'] = le.fit_transform(test_csv['Smoke'])
test_csv['Weight_Risk'] = le.fit_transform(test_csv['Weight_Risk'])
test_csv['Diabetes'] = le.fit_transform(test_csv['Diabetes'])
# 바꾼 컬럼들 밸류 카운트 문제없음

# print(train_csv['Gender'].value_counts())
# print(train_csv['Country'].value_counts())
# print(train_csv['Race'].value_counts())
# print(train_csv['Family_Background'].value_counts())
# print(train_csv['Radiation_History'].value_counts())
# print(train_csv['Iodine_Deficiency'].value_counts())
# print(train_csv['Smoke'].value_counts())
# print(train_csv['Weight_Risk'].value_counts())
# print(train_csv['Diabetes'].value_counts())

# exit()

##################### x, y ######################
# print(train_csv.columns)
# ['Age', 'Gender', 'Country', 'Race', 'Family_Background',
#        'Radiation_History', 'Iodine_Deficiency', 'Smoke', 'Weight_Risk',
#        'Diabetes', 'Nodule_Size', 'TSH_Result', 'T4_Result', 'T3_Result',
#        'Cancer']

# 제거할 컬럼
deleteCol = ["T3_Result", "Nodule_Size", "Age", "T4_Result", "TSH_Result"]
train_csv = train_csv.drop(deleteCol, axis = 1)
test_csv = test_csv.drop(deleteCol, axis = 1)

# x, y 생성
x = train_csv.drop(['Cancer'], axis = 1)
y = train_csv['Cancer']

# y = to_categorical(y)

# print(pd.value_counts(y))
# 0    76700
# 1    10459

# # x 개수 줄이기
# from imblearn.under_sampling import RandomUnderSampler

# rus = RandomUnderSampler(sampling_strategy=1.0, random_state=42)
# x, y = rus.fit_resample(x, y)

# print(pd.value_counts(y_resampled))  # Cancer = 0과 1의 개수 확인
# 0    10459
# 1    10459

#################### 1. 초기 분할 (학습+검증용 / 최종 테스트용) #################################
# 기존 코드에서 이 부분이 x_train, x_test, y_train, y_test를 만듭니다.
# 이름을 명확히 하기 위해 x_temp_train, y_temp_train으로 받겠습니다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
    stratify=y,
)

#################### 2. 검증 데이터 분할 (SMOTE 적용 전 데이터에서) #####################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size=0.1, random_state=myRand, shuffle=True,
    stratify=y_train,
)

#################### 3. SMOTE 적용 (순수 학습 세트에만) -> 미적용 #################################
# sm = SMOTE(sampling_strategy=0.5, k_neighbors=3, random_state=55)
# # x_train_final, y_train_final로 명명
# x_train_final, y_train_final = sm.fit_resample(x_train_for_smote, y_train_for_smote)

# 필요시 shuffle
x_train, y_train = shuffle(x_train, y_train, random_state=myRand)


############################## 4. Scaler 적용 ###################################
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()
# SMOTE 적용된 최종 학습 데이터로 fit 및 transform
x_train = scaler.fit_transform(x_train)
# 검증 데이터와 테스트 데이터에는 transform만 적용
x_valid = scaler.transform(x_valid)
x_test = scaler.transform(x_test)

test_csv = scaler.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링

# 한번 더 스케일링
scaler2 = MinMaxScaler()

x_train = scaler2.fit_transform(x_train)
x_valid = scaler2.transform(x_valid)
x_test = scaler2.transform(x_test)

test_csv = scaler2.transform(test_csv) # 제출용 test_csv도 동일하게 스케일링

############################## 4-1 클래스 가중치 ###################################
class_weights_values = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train), # 원본 학습 데이터의 y 사용
    y=y_train
)
class_weight_dict = {i: class_weights_values[i] for i in range(len(class_weights_values))}
# print(f"계산된 클래스 가중치: {class_weight_dict}")

############################### 5. Model ################################
model = Sequential()
model.add(Dense(32, input_dim = x_train.shape[1]))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.4))

model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1, activation = 'sigmoid'))

# custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.00005)
model.compile(loss='binary_crossentropy',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=['acc', F1Score(num_classes=1, threshold=0.5, name='f1_score')])


es1 = EarlyStopping(monitor='val_f1_score', mode='max', verbose=1,
                   patience=esPatience, restore_best_weights=True)
es2 = EarlyStopping(monitor='val_acc', mode='max', verbose=1,
                   patience=esPatience, restore_best_weights=True)
es3 = EarlyStopping(monitor='val_loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=lrPatience, verbose=1)


######################### mcp 세이브 파일명 만들기 ####################################
from tensorflow.python.keras.callbacks import ModelCheckpoint
import datetime
# date = datetime.datetime.now()
# data_str = date.strftime("%m%d_%H%M")

# path = './_save/keras28_mcp/11_dacon_Thyroid/'
# filename = '{epoch:04d}-{val_loss:.4f}.hdf5'
# myFilepath = "".join([path, 'k28_', data_str, '_', filename])

# mcp = ModelCheckpoint(
#     monitor = 'val_loss',
#     mode = 'auto',
#     save_best_only=True,
#     filepath = myFilepath
# )

hist = model.fit(x_train, y_train,
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 callbacks=[es1],
                 validation_data=(x_valid, y_valid),
                 class_weight=class_weight_dict # 계산된 클래스 가중치 적용
                )

######################### 평가, 예측 ####################################
results = model.evaluate(x_test, y_test)

threshold = 0.5 # 낮출수록 Recall 증가, 높이면 Precision 증가
y_predict = (model.predict(x_test) > threshold).astype(int)

accScore = accuracy_score(y_test, y_predict)
f1Score = f1_score(y_test, y_predict, average='binary')  # binary classification에 적합
    
print(f"patience : {esPatience}, myBatch_size : {myBatch}, loss : {results[0]}, acc : {round(results[1], 8)}, F1Score : {f1Score}")
print('rand_state : ', myRand)

######################### 최고의 threshold 찾기 ###########################
# y_pred_probs = model.predict(x_valid_scaled) # 검증 데이터에 대한 확률 예측

# best_f1 = 0
# best_threshold = 0.5

# for threshold_val in np.arange(0.1, 1.0, 0.01): # 0.1부터 0.99까지 0.01 간격으로 테스트
#     y_pred_binary = (y_pred_probs > threshold_val).astype(int)
#     current_f1 = f1_score(y_valid, y_pred_binary, average='binary')

#     print(f"Threshold: {threshold_val:.2f}, F1 Score: {current_f1:.4f}")

#     if current_f1 > best_f1:
#         best_f1 = current_f1
#         best_threshold = threshold_val

# print(f"\nBest Threshold: {best_threshold:.2f} with F1 Score: {best_f1:.4f}")

######################### 파일 맹글기 ###########################
import datetime
date = datetime.datetime.now()
date_str = date.strftime("%m%d_%H%M")

######################### 마지막 세이브 ####################################
MWpath = 'c:/study2505/_save/keras28_mcp/11_dacon_Thyroid/'
model.save(MWpath + date_str + 'model_weights.h5')

Fpath = './_data/dacon/Thyroid/'

filename = '.csv'
f1_str = str(np.round(f1Score, 6))
myFilepath = "".join([Fpath, 'sample_submission_', date_str, '_', f1_str, filename])

y_submit_probabilities = model.predict(test_csv) # 스케일링된 test_csv 사용
y_submit = (y_submit_probabilities > threshold).astype(int)

submission_csv['Cancer'] = y_submit

submission_csv.to_csv(myFilepath, index=False)

print(date_str)
