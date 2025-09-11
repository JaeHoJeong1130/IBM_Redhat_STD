"""
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation, SimpleRNN, LSTM, GRU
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
esPatience = 100
count = 0
# IGBatch = 2

path = 'C:/study2505/_data/kaggle/yena/'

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

# # 나중에 DataFrame으로 되돌릴 때 사용하기 위해 원본 컬럼명을 저장해둡니다.
# # 'wd (deg)'를 제외한 컬럼들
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

############################### Data split #########################################
# data_csv = pd.read_csv(path + 'jena_climate_scale.csv')

# timesteps = 288

# def split_data(dataset, size):
#     list = []
#     for i in range(len(dataset) - size + 1):
#         subset = dataset[i : (i + size)]
#         list.append(subset)
    
#     return np.array(list)

# data = split_data(data_csv, timesteps) # 트레인 x, y 데이터

# # print(data)
# # print(data.shape) # (420264, 288, 16)

# # 예측해야할 y랑 겹치는게 train에 있으면 안됨 @!!!!!!!!@@@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@
# x = data[:-144, :-144, :-1]
# y = data[:-144, 144: , -1]

# print(x.shape, y.shape) # (420120, 144, 15) (420120, 144)

# np.save(path + 'x.npy', arr = x)
# np.save(path + 'y.npy', arr = y)

# # x_predict 생성
# x_predict = data[-1, :-144, :-1]
# x_predict = x_predict.reshape(1, 144, 15)
# np.save(path + 'x_predict.npy', arr = x_predict)

# print(x_predict)
# print(x_predict.shape) # (1, 144, 15)

# print("Data split 완료")
# exit()

##############################################################################
############################### LOAD #########################################
x = np.load(path + "x.npy")
y = np.load(path + "y.npy")

x_predict = np.load(path + "x_predict.npy")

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
model.add(SimpleRNN(10, input_shape = (144, 15), activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(128, activation='relu'))
model.add(Dense(144))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss = 'mse', optimizer = 'adam',
              )

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=esPatience, restore_best_weights=True)

model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
        validation_data=(x_valid, y_valid),
        callbacks = [es])


###############################################################################
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)
print('[test] loss : ', results)

y_pred = model.predict(x_test)

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, y_pred)
print('[test] RMSE : ', rmse)

###############################################################################
################################# 마지막 작업 ###################################
import datetime
date = datetime.datetime.now()
date_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = 'C:/study2505/_data/kaggle/yena/mw/'
model.save(MWpath + date_str + 'model_weights.h5')

path = 'C:/study2505/_data/kaggle/yena/'

submission_csv = pd.read_csv(path + 'sample_submit.csv')

y_pred_submit = np.round(model.predict(x_predict), 1) # 변경된 x_predict를 사용
y_pred_submit = y_pred_submit.flatten() # 또는 y_pred_submit[0],  첫 번째 차원(배치 차원)을 제거

submission_csv['wd (deg)'] = y_pred_submit

myFilepath = "".join([path, 'jena_JeongJaeHo_submit_', date_str, '.csv'])
submission_csv.to_csv(myFilepath, index=False)

################################ 제출 파일 RMSE ######################################

sub_answer = y[-1]

rmse2 = RMSE(sub_answer, y_pred_submit)

print('[Final] RMSE : ', rmse2)

"""

"""
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation, SimpleRNN, LSTM, GRU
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
esPatience = 100
count = 0
# IGBatch = 2

path = 'C:/study2505/_data/kaggle/yena/'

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

# # 나중에 DataFrame으로 되돌릴 때 사용하기 위해 원본 컬럼명을 저장해둡니다.
# # 'wd (deg)'를 제외한 컬럼들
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

############################### Data split #########################################
# data_csv = pd.read_csv(path + 'jena_climate_scale.csv')

# timesteps = 288

# def split_data(dataset, size):
#     list = []
#     for i in range(len(dataset) - size + 1):
#         subset = dataset[i : (i + size)]
#         list.append(subset)
    
#     return np.array(list)

# data = split_data(data_csv, timesteps) # 트레인 x, y 데이터

# # print(data)
# # print(data.shape) # (420264, 288, 16)

# # 예측해야할 y랑 겹치는게 train에 있으면 안됨 @!!!!!!!!@@@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@
# x = data[:-144, :-144, :-1]
# y = data[:-144, 144: , -1]

# print(x.shape, y.shape) # (420120, 144, 15) (420120, 144)

# np.save(path + 'x.npy', arr = x)
# np.save(path + 'y.npy', arr = y)

# # x_predict 생성
# x_predict = data[-1, :-144, :-1]
# x_predict = x_predict.reshape(1, 144, 15)
# np.save(path + 'x_predict.npy', arr = x_predict)

# print(x_predict)
# print(x_predict.shape) # (1, 144, 15)

# print("Data split 완료")
# exit()

##############################################################################
############################### LOAD #########################################
x = np.load(path + "x.npy")
y = np.load(path + "y.npy")

x_predict = np.load(path + "x_predict.npy")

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
model.add(SimpleRNN(10, input_shape = (144, 15)))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dense(128, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))

model.add(Dense(64, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))

model.add(Dense(32, kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(144))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss = 'mse', optimizer = 'adam',
              )

es = EarlyStopping(monitor='val_loss', mode='min',
                   patience=esPatience, restore_best_weights=True)

model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
        validation_data=(x_valid, y_valid),
        callbacks = [es])


###############################################################################
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)
print('[test] loss : ', results)

y_pred = model.predict(x_test)

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, y_pred)
print('[test] RMSE : ', rmse)

###############################################################################
################################# 마지막 작업 ###################################
import datetime
date = datetime.datetime.now()
date_str = date.strftime("%m%d_%H%M")

############################### 모델 + 가중치 저장 ###############################
MWpath = 'C:/study2505/_data/kaggle/yena/mw/'
model.save(MWpath + date_str + 'model_weights.h5')

path = 'C:/study2505/_data/kaggle/yena/'

submission_csv = pd.read_csv(path + 'sample_submit.csv')

y_pred_submit = np.round(model.predict(x_predict), 1) # 변경된 x_predict를 사용
y_pred_submit = y_pred_submit.flatten() # 또는 y_pred_submit[0],  첫 번째 차원(배치 차원)을 제거

submission_csv['wd (deg)'] = y_pred_submit

myFilepath = "".join([path, 'jena_JeongJaeHo_submit_', date_str, '.csv'])
submission_csv.to_csv(myFilepath, index=False)

################################ 제출 파일 RMSE ######################################

sub_answer = y[-1]

rmse2 = RMSE(sub_answer, y_pred_submit)

print('[Final] RMSE : ', rmse2)
"""

""" 
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation, SimpleRNN, LSTM, GRU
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

path = 'C:/study2505/_data/kaggle/yena/'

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

############################### Data split #########################################
# data_csv = pd.read_csv(path + 'jena_climate_scale.csv')

# timesteps = 288

# def split_data(dataset, size):
#     list = []
#     for i in range(len(dataset) - size + 1):
#         subset = dataset[i : (i + size)]
#         list.append(subset)
    
#     return np.array(list)

# data = split_data(data_csv, timesteps) # 트레인 x, y 데이터

# # print(data)
# # print(data.shape) # (420264, 288, 16)

# # 예측해야할 y랑 겹치는게 train에 있으면 안됨 @!!!!!!!!@@@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@
# x = data[:-144, :-144, :-1]
# y = data[:-144, 144: , -1]

# print(x.shape, y.shape) # (420120, 144, 15) (420120, 144)

# np.save(path + 'x.npy', arr = x)
# np.save(path + 'y.npy', arr = y)

# # x_predict 생성
# x_predict = data[-1, :-144, :-1]
# x_predict = x_predict.reshape(1, 144, 15)
# np.save(path + 'x_predict.npy', arr = x_predict)

# print(x_predict)
# print(x_predict.shape) # (1, 144, 15)

# print("Data split 완료")
# exit()

##############################################################################
############################### LOAD #########################################
x = np.load(path + "x.npy")
y = np.load(path + "y.npy")

x_predict = np.load(path + "x_predict.npy")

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
model.add(SimpleRNN(10, input_shape = (144, 15), activation='relu'))
model.add(Dense(32, activation='relu'))
# model.add(Dense(32, activation='relu'))
model.add(Dense(64, activation='relu'))
# model.add(Dense(64, activation='relu'))
model.add(Dense(128, activation='relu'))
# model.add(Dense(128, activation='relu'))
model.add(Dense(144))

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
MWpath = 'C:/study2505/_data/kaggle/yena/mw/'
model.save(MWpath + date_str + 'model_weights.h5')

path = 'C:/study2505/_data/kaggle/yena/'

submission_csv = pd.read_csv(path + 'sample_submit.csv')

y_pred_submit = np.round(model.predict(x_predict), 1) # 변경된 x_predict를 사용
y_pred_submit = y_pred_submit.flatten() # 또는 y_pred_submit[0],  첫 번째 차원(배치 차원)을 제거

submission_csv['wd (deg)'] = y_pred_submit

myFilepath = "".join([path, 'jena_JeongJaeHo_submit_', date_str, '.csv'])
submission_csv.to_csv(myFilepath, index=False)

################################ 제출 파일 RMSE ######################################

sub_answer = y[-1]

rmse2 = RMSE(sub_answer, y_pred_submit)

print('[Final] RMSE : ', rmse2)
"""









