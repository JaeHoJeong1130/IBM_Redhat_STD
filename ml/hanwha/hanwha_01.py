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
myBatch = 64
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
count = 0
# IGBatch = 2
path = '/home/jjh/Project/_data/hanwha/'

########################## sample submit csv 생성 ###############################
# submit_csv = pd.read_csv(path + 'hanwhaaerospace250711.csv', encoding='cp949')

# # print(submit_csv.columns)
# # # Index(['일자', '시가', '고가', '저가', '종가', '대비', 'Unnamed: 6', '등락률', '거래량',
# # #        '금액(백만)', '신용비', '개인', '기관', '외인(수량)', '외국계', '프로그램', '외인비'],
# # #       dtype='object')

# submit_csv = submit_csv.drop(columns = ['고가', '저가', '종가', '대비', 'Unnamed: 6', 
#                                         '등락률', '거래량', '금액(백만)', '신용비', '개인', '기관', 
#                                         '외인(수량)', '외국계', '프로그램', '외인비'])

# submit_csv = submit_csv[:1]
# submit_csv.to_csv(path + 'answer.csv', index = False, encoding='utf-8-sig') # 정답 파일 (평가용)

# submit_csv['시가'] = 0 # 0으로 채우기

# submit_csv.to_csv(path + 'sample_submit.csv', index = False, encoding='utf-8-sig') # 예측 되기전 파일

# print("sample submit csv 생성 완료")
# exit()

######################## 전처리 ###############################
# data_csv = pd.read_csv(path + 'hanwhaaerospace250711.csv', encoding='cp949')

# data_csv['일자'] = pd.to_datetime(data_csv['일자'])

# # ================== 특정 날짜 범위 데이터 삭제 ==================
# print(f"삭제 전 데이터 개수: {len(data_csv)}")
# start_date = '2009-01-29'
# end_date = '2009-02-19'
# # '일자'가 해당 범위에 속하지 않는(~, not) 데이터만 남깁니다.
# data_csv = data_csv[~data_csv['일자'].between(start_date, end_date)]
# print(f"'{start_date}'부터 '{end_date}'까지의 데이터 삭제 후 개수: {len(data_csv)}\n")
# # ==============================================================

# # ================== 특정 날짜 범위 데이터 삭제 ==================
# print(f"삭제 전 데이터 개수: {len(data_csv)}")
# start_date = '2024-08-29'
# end_date = '2024-09-26'
# # '일자'가 해당 범위에 속하지 않는(~, not) 데이터만 남깁니다.
# data_csv = data_csv[~data_csv['일자'].between(start_date, end_date)]
# print(f"'{start_date}'부터 '{end_date}'까지의 데이터 삭제 후 개수: {len(data_csv)}\n")
# # ==============================================================

# # ================== 날짜 정렬 및 인덱스 재설정 ==================
# # '일자' 컬럼을 기준으로 오름차순 정렬하고 인덱스를 초기화합니다.
# data_csv = data_csv.sort_values(by='일자').reset_index(drop=True)
# # ==============================================================

# data_csv['year'] = data_csv['일자'].dt.year
# data_csv['day'] = data_csv['일자'].dt.day
# data_csv['month'] = data_csv['일자'].dt.month
# data_csv['요일'] = data_csv['일자'].dt.dayofweek

# openingprice = data_csv['시가']

# data_csv = data_csv.drop(columns = ['일자', '시가'])

# data_csv['시가'] = openingprice

# # ================== '대비' 컬럼 변환 시작 ==================
# # 1. 기호(▲, ▼)를 숫자(1, -1)로 매핑합니다.
# sign_map = {'▲': 1, '▼': -1}
# data_csv['대비'] = data_csv['대비'].map(sign_map)

# # 2. NaN 값을 0으로 채우고, 전체 컬럼을 정수(int) 타입으로 바꿉니다.
# data_csv['대비'] = data_csv['대비'].fillna(0).astype(int)
# # ==========================================================

# print(data_csv.shape) # (4280, 19)

# print(data_csv)

# data_csv.to_csv(path + 'hanwhaaerospace_modi.csv', index=False, encoding='utf-8-sig')

# exit()

############################ Scaler 적용 ###################################
data_csv = pd.read_csv(path + 'hanwhaaerospace_modi.csv')

# [개선된 코드] 데이터프레임의 모든 컬럼을 대상으로 변환 시도
print("데이터 타입 자동 변환을 시작합니다...")
for col in data_csv.columns:
    # 1. 컬럼 타입이 'object'(문자열)인지 확인
    if data_csv[col].dtype == 'object':
        try:
            # 2. 쉼표(,)를 제거하고 숫자(float) 타입으로 변환 시도
            data_csv[col] = data_csv[col].str.replace(',', '').astype(float)
            print(f"  -> '{col}' 컬럼을 숫자형으로 성공적으로 변환했습니다.")
        except ValueError:
            # 3. 숫자 변환이 불가능한 컬럼(순수 문자열 등)이면 그냥 통과
            print(f"  -> '{col}' 컬럼은 숫자형으로 변환할 수 없어 건너뜁니다.")
print("데이터 타입 자동 변환 완료.\n")

scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

# 2. 모든 숫자 컬럼에 적용할 스케일러 생성
#    '시가'도 함께 스케일링하기 위해 모든 데이터를 변환합니다.
scaled_data_np = scaler.fit_transform(data_csv)

# 보기 쉽게 데이터프레임으로 다시 만듭니다.
scaled_df = pd.DataFrame(scaled_data_np, columns=data_csv.columns)

# 결과 확인
print("\n스케일링 적용 후 데이터 샘플:")
print(scaled_df.head())

# 최종 데이터프레임을 CSV 파일로 저장
scaled_df.to_csv(path + 'hanwhaaerospace_scale.csv', index=False, encoding='utf-8-sig')

# exit()

############################# Data split #########################################
data_csv = pd.read_csv(path + 'hanwhaaerospace_scale.csv')

# x 20일, y 1일 시가
timesteps = 21

def split_data(dataset, size):
    list = []
    for i in range(len(dataset) - size + 1):
        subset = dataset[i : (i + size)]
        list.append(subset)
    
    return np.array(list)

data = split_data(data_csv, timesteps) # 트레인 x, y 데이터

# print(data)
# print(data.shape) # (4260, 21, 19)

# 예측해야할 y랑 겹치는게 train에 있으면 안됨 @!!!!!!!!@@@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@@!!!!!!@@@
x = data[:-2, :-1, :-1]
y = data[:-2, -1 , -1]

print(x.shape, y.shape) # (4184, 60, 19) (4184,)

np.save(path + 'x.npy', arr = x)
np.save(path + 'y.npy', arr = y)

# x_predict 생성
x_predict = data[-2, :-1, :-1]
x_predict = x_predict.reshape(1, 20, 19)
np.save(path + 'x_predict.npy', arr = x_predict)

print("Data split 완료")
# exit()

##############################################################################
############################### LOAD #########################################
x = np.load(path + "x.npy")
y = np.load(path + "y.npy")

x_predict = np.load(path + "x_predict.npy")

############################### train / test ##################################
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.1, random_state = myRand, shuffle = False,
)

############################## train / valid ################################
x_train, x_valid, y_train, y_valid = train_test_split(
    x_train, y_train, test_size = 0.1, random_state = myRand, shuffle = False,
)

##############################################################################
################################ Model #######################################
model = Sequential()
model.add(GRU(32, input_shape = (x_train.shape[1], x_train.shape[2]), activation='relu'))
model.add(Dense(128))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.5))

model.add(Dense(64))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.3))

model.add(Dense(32))
model.add(BatchNormalization())
model.add(Activation('relu'))
model.add(Dropout(0.25))
model.add(Dense(1))

##############################################################################
################################ 컴파일,훈련 ###################################
model.compile(loss='mse', optimizer='adam',
              metrics=['mae']) 

es = EarlyStopping(monitor='val_loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch, verbose = 2,
        validation_data=(x_valid, y_valid),
        callbacks = [es])


###############################################################################
from sklearn.metrics import mean_absolute_error
################################ 평가 및 예측 ###################################
results = model.evaluate(x_test, y_test)
print(f'[test] loss(mse) : {results[0]}')
print(f'[test] mae : {results[1]}') # results의 두 번째 값이 mae입니다.

y_pred = model.predict(x_test)

# RMSE 함수 대신 MAE를 직접 계산하여 확인할 수도 있습니다.
mae = mean_absolute_error(y_test, y_pred)
print(f'[test] MAE (sklearn) : {mae}')

###############################################################################
import datetime
date = datetime.datetime.now()
################################# 마지막 작업 ###################################
date_str = date.strftime("%m%d_%H%M%S")

submission_csv = pd.read_csv(path + 'sample_submit.csv')

# [중요] 예측 결과에 역변환 적용
y_pred_scaled = model.predict(x_predict) # 모델 예측값은 스케일링된 상태

# y값(시가)만 역변환하기 위한 더미 배열 생성
# 스케일러는 원래 데이터의 전체 shape을 기대하므로, 예측값을 원래 위치에 넣고 나머지는 0으로 채웁니다.
dummy_array = np.zeros((y_pred_scaled.shape[0], x.shape[2] + 1))
dummy_array[:, -1] = y_pred_scaled.flatten() # 예측값을 마지막 '시가' 컬럼 위치에 삽입

# 스케일러를 사용해 역변환
y_pred_original_full = scaler.inverse_transform(dummy_array)
final_prediction = y_pred_original_full[:, -1]

print(f"스케일링된 예측값: {y_pred_scaled[0][0]}")
print(f"원래 스케일로 복원된 예측 시가: {final_prediction[0]}")
# submission_csv 파일 생성 시에도 이 y_pred_original 값을 사용해야 합니다.
submission_csv['시가'] = np.round(final_prediction)

myFilepath = "".join([path, '정재호_', date_str, '.csv'])
submission_csv.to_csv(myFilepath, index=False)

datasets = pd.read_csv(path + 'hanwhaaerospace_scale.csv', encoding='utf-8-sig')
y_answer = datasets.iloc[-1, -1]

mae = mean_absolute_error([y_answer], final_prediction)
print(f'[Final] MAE (sklearn) : {mae}')
