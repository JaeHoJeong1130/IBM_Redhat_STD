import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation, SimpleRNN, LSTM, GRU, Conv1D, Flatten, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.utils import shuffle


###############################################################################
################################# 변수 선언 ####################################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 111111
myBatch = 1024
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
esPatience = 100
count = 0
# IGBatch = 2

path = 'C:/study2505/_data/kaggle/jena/'

########################## sample submit csv 생성 ###############################
# submit_csv = pd.read_csv(path + 'jena_climate_2009_2016.csv')

# # print(data_csv.columns)
# # Index(['Date Time', 'p (mbar)', 'T (degC)', 'Tpot (K)', 'Tdew (degC)',
# #        'rh (%)', 'VPmax (mbar)', 'VPact (mbar)', 'VPdef (mbar)', 'sh (g/kg)',
# #        'H2OC (mmol/mol)', 'rho (g/m**3)', 'wv (m/s)', 'max. wv (m/s)',
# #        'wd (deg)'],)

# submit_csv = submit_csv.drop(columns = ['p (mbar)', 'T (degC)', 'Tpot (K)', 'Tdew (degC)',
#        'rh (%)', 'VPmax (mbar)', 'VPact (mbar)', 'VPdef (mbar)', 'sh (g/kg)',
#        'H2OC (mmol/mol)', 'rho (g/m**3)', 'wv (m/s)', 'max. wv (m/s)',
#        ])

# submit_csv = submit_csv[-144:]
# submit_csv.to_csv(path + 'sample_submit.csv', index = False) # 정답 파일 (평가용)

# submit_csv['wd (deg)'] = 0 # 0으로 채우기

# submit_csv.to_csv(path + 'sample_submit.csv', index = False) # 예측 되기전 파일

# print("sample submit csv 생성 완료")
# exit()

########################## Date Time 컬럼 활용 ###############################
# data_csv = pd.read_csv(path + 'jena_climate_2009_2016.csv')

# data_csv['Date Time'] = pd.to_datetime(data_csv['Date Time'])
# data_csv['hour'] = data_csv['Date Time'].dt.hour
# data_csv['month'] = data_csv['Date Time'].dt.month

# wd = data_csv['wd (deg)']

# data_csv = data_csv.drop(columns = ['Date Time', 'wd (deg)'])

# data_csv['wd (deg)'] = wd

# print(data_csv.shape) # (420551, 16)

# data_csv.to_csv(path + 'jena_climate_modi.csv', index = False)

# print("Date Time 컬럼 활용 완료")
# exit()

############################## Scaler 적용 ###################################
############# @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ ##################
# data_csv = pd.read_csv(path + 'jena_climate_modi.csv')

# # scaler = MinMaxScaler()
# # scaler = StandardScaler()
# # scaler = MaxAbsScaler()
# scaler = RobustScaler()

# # 원본 컬럼명을 저장, 'wd (deg)'를 제외한 컬럼들 
# original_columns = data_csv.drop(['wd (deg)'], axis=1).columns

# wd_data = data_csv['wd (deg)']

# train_data = data_csv.drop(['wd (deg)'], axis = 1)

# train_data = scaler.fit_transform(train_data) # 넘파이 배열
# # print("Shape:", scaled_data_np.shape) # (420551, 15)

# scaled_train_df = pd.DataFrame(train_data, columns=original_columns)
# scaled_train_df['wd (deg)'] = wd_data


# scaled_train_df.to_csv(path + 'jena_climate_scale.csv', index = False)

# print("Scaler 적용 완료")
# exit()

##############################################################################
############################### LOAD #########################################
# 최종 예측에 사용할 데이터는 원본 데이터의 마지막 144개 행입니다.
# 이 데이터를 사용해 학습이 끝난 모델로 미래 144개의 'wd (deg)'를 예측합니다.
# x_predict를 만드는 부분도 아래에서 함께 처리합니다.

path = 'C:/study2505/_data/kaggle/jena/'
datasets = pd.read_csv(path + 'jena_climate_scale.csv')

# 1. 데이터셋 전체에서 Feature(x)와 Target(y) 분리
features = datasets.drop(['wd (deg)'], axis=1)
target = datasets['wd (deg)']

# 2. 미래(144스텝 후)를 예측하기 위한 데이터 구조 생성
# y: 144번째 타임스텝부터 끝까지를 타겟으로 설정합니다.
y = target.iloc[144:]

# x: y에 맞춰서 x 데이터를 설정합니다. x의 i번째 데이터는 y의 i번째 데이터를 예측하는데 사용됩니다.
# 즉, x의 0번 행 -> y의 0번 행 (원본 데이터 기준 144번 행)을 예측
# 따라서 x는 처음부터 (끝 - 144)까지의 데이터를 사용합니다.
x = features.iloc[:-144]

# 3. 최종 제출용(submission) 예측에 사용할 입력 데이터 생성
# 학습에 사용되지 않은 가장 마지막 144개의 데이터를 x_predict로 사용합니다.
x_predict = features.iloc[-144:]

# print("x shape:", x.shape) # (420407, 15)
# print("y shape:", y.shape) # (420407,)
# print("x_predict shape:", x_predict.shape) # (144, 15)

# iloc로 잘라냈기 때문에 인덱스가 맞지 않을 수 있습니다. 인덱스를 리셋해줍니다.
x = x.reset_index(drop=True)
y = y.reset_index(drop=True)
x_predict = x_predict.reset_index(drop=True)

############################### train / test ##################################
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = True,
)

############################## train / valid ################################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size = 0.1, random_state = myRand, shuffle = True,
)

###############################################################################
################################# Model #######################################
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
model.add(Dropout(0.5))
model.add(Dense(1))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss = 'mse', optimizer = 'adam',
              )

es = EarlyStopping(monitor='val_loss', mode='min', verbose = 1,
                   patience=esPatience, restore_best_weights=True)

model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch, verbose = 2,
        validation_data=(x_valid, y_valid),
        callbacks = [es])

###############################################################################
def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)
print('[test] loss : ', results)

y_pred = model.predict(x_test)

rmse = RMSE(y_test, y_pred)
print('[test] RMSE : ', rmse)

###############################################################################
import datetime
date = datetime.datetime.now()
################################# 마지막 작업 ###################################
date_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = 'C:/study2505/_data/kaggle/jena/mw/'
model.save(MWpath + date_str + 'model_weights_DNN01.h5')

path = 'C:/study2505/_data/kaggle/jena/'

submission_csv = pd.read_csv(path + 'sample_submit.csv')

y_pred_submit = np.round(model.predict(x_predict), 1) # 변경된 x_predict를 사용
y_pred_submit = y_pred_submit.flatten() # 또는 y_pred_submit[0],  첫 번째 차원(배치 차원)을 제거

submission_csv['wd (deg)'] = y_pred_submit

myFilepath = "".join([path, 'jena_JeongJaeHo_submit_', date_str, '_DNN02.csv'])
submission_csv.to_csv(myFilepath, index=False)

################################ 제출 파일 RMSE ######################################

path = 'C:/study2505/_data/kaggle/jena/'

학생csv = myFilepath
# 학생csv = 'jena_JeongJaeHo_submit_0623_1520_Conv1D.csv'

datasets = pd.read_csv(path + 'jena_climate_2009_2016.csv', index_col=0)

y_정답 = datasets.iloc[-144:, -1]

학생꺼 = pd.read_csv(학생csv, index_col=0)
# 학생꺼 = pd.read_csv(path + 학생csv, index_col=0)

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_정답, 학생꺼)
print("RMSE : ", rmse)

