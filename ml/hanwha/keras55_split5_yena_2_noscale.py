import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Layer, Activation, SimpleRNN, LSTM, GRU, Bidirectional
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
myBatch = 4096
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

# # submit_csv = submit_csv[-144:]
# # submit_csv.to_csv(path + 'sample_submit.csv', index = False) # 정답 파일 (평가용)

# submit_csv['wd (deg)'] = 0 # 0으로 채우기

# submit_csv.to_csv(path + 'sample_submit_noscale.csv', index = False) # 예측 되기전 파일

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

# data_csv.to_csv(path + 'jena_climate_modi_noscale.csv', index = False)

# print("Date Time 컬럼 활용 완료")
# exit()

############################### Data split #########################################
# data_csv = pd.read_csv(path + 'jena_climate_modi_noscale.csv')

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

# np.save(path + 'x_noscale.npy', arr = x)
# np.save(path + 'y_noscale.npy', arr = y)

# # x_predict 생성
# x_predict = data[-1, :-144, :-1]
# x_predict = x_predict.reshape(1, 144, 15)
# np.save(path + 'x_predict_noscale.npy', arr = x_predict)

# print(x_predict)
# print(x_predict.shape) # (1, 144, 15)

# print("Data split 완료")
# exit()

##############################################################################
############################### LOAD #########################################
x = np.load(path + "x_noscale.npy")
y = np.load(path + "y_noscale.npy")

x_predict = np.load(path + "x_predict_noscale.npy")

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
model.add(Bidirectional(SimpleRNN(10, activation='relu'), input_shape = (144, 15)))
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
model.save(MWpath + date_str + 'model_weights_noscale.h5')

path = 'C:/study2505/_data/kaggle/jena/'

submission_csv = pd.read_csv(path + 'sample_submit_noscale.csv')

y_pred_submit = np.round(model.predict(x_predict), 1) # 변경된 x_predict를 사용
y_pred_submit = y_pred_submit.flatten() # 또는 y_pred_submit[0],  첫 번째 차원(배치 차원)을 제거

submission_csv['wd (deg)'] = y_pred_submit

myFilepath = "".join([path, 'jena_JeongJaeHo_submit_', date_str, '_noscale.csv'])
submission_csv.to_csv(myFilepath, index=False)

################################ 제출 파일 RMSE ######################################

path = 'C:/study2505/_data/kaggle/jena/'

학생csv = myFilepath

datasets = pd.read_csv(myFilepath, index_col=0)

y_정답 = datasets.iloc[-144:, -1]

학생꺼 = pd.read_csv(path + 학생csv, index_col=0)

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_정답, 학생꺼)
print("RMSE : ", rmse)

