# https://dacon.io/competitions/official/235576/overview/description

import numpy as np
import pandas as pd

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# pd.set_option('display.max_rows', None)  # 모든 행 표시
# pd.set_option('display.max_columns', None)  # 모든 열 표시
# pd.set_option('display.width', 1000)  # 출력 너비 설정
# pd.set_option('display.max_colwidth', None)  # 긴 문자열 표시

# 1.
path = './_data/dacon/따릉이/'
train_csv = pd.read_csv(path + 'train.csv', index_col = 0)
# print(train_csv)    # [1459 rows x 10 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0)
#print(test_csv)     # [715 rows x 9 columns]
submission_csv = pd.read_csv(path + 'submission.csv', index_col = 0)
# print(submission_csv)     # [715 rows x 1 columns]

# print(train_csv.info())
# print(train_csv.describe())
# print(train_csv.isna().sum())

####################################### 결측치 처리 1. 삭제 ##########################################

# train_csv = train_csv.dropna()  # [1328 rows x 10 columns]
# print(train_csv)

####################################### 결측치 처리 2. 평균값 넣기 + 추정값 넣기 ##########################################

train_csv = train_csv.fillna(train_csv.mean())
# print(train_csv)

# id 936 -> 1420
train_csv.iloc[934, 1] = 11.5
train_csv.iloc[934, 2] = 0.0
train_csv.iloc[934, 3] = 1
train_csv.iloc[934, 4] = 74
train_csv.iloc[934, 5] = 2000
train_csv.iloc[934, 6] = 0.026
train_csv.iloc[934, 7] = 26
train_csv.iloc[934, 8] = 22

# id 1553
train_csv.iloc[1035, 2] = 1.0

train_csv.to_csv(path + 'new_train.csv')
# train 데이터 바꿔주기
train_csv = pd.read_csv(path + 'new_train.csv', index_col = 0)

####################################### 테스트 데이터도 결측 ##########################################
test_csv = test_csv.fillna(test_csv.mean())
# print(test_csv)

# id 1096
test_csv.iloc[653, 2] = 1.0

test_csv.to_csv(path + 'new_test.csv')
# test 데이터 바꿔주기
test_csv = pd.read_csv(path + 'new_test.csv', index_col = 0)

###################### 변수 선언 ############################
num = 70
myRand = 112
maxRand = 0
myEpochs = 999999
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
myPatience = 500
count = 0

###################### 시작 ############################
x = train_csv.drop(['count'], axis = 1)
y = train_csv['count']  # count 컬럼만 빼서 y에 넣음

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand
)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 9))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

from tensorflow.keras.callbacks import EarlyStopping
es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = myPatience,
    restore_best_weights = True,
)

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es])

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}, patience : {myPatience}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)

######################### 파일 맹글기 ###########################

y_submit = model.predict(test_csv)

submission_csv['count'] = y_submit

submission_csv.to_csv(path + 'submission_csv_0526_8.csv')

mf = pd.read_csv(path + "submission_csv_0526_8.csv")

# count 컬럼의 음수 값을 0으로 변경
mf["count"] = mf["count"].apply(lambda x: max(x, 0))

# 변경된 데이터 저장
mf.to_csv(path + "submission_csv_0526_8_modified.csv", index=False)

###################### 그리기 ############################
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'  # 윈도우라면

# print(hist.history['loss'])
plt.figure(figsize=(10, 5))
plt.plot(hist.history['loss'], c='red', label = 'loss') # y값만 넣으면 시간 순으로 그림 그림
plt.plot(hist.history['val_loss'], c='blue', label = 'val_loss')
plt.title('따릉이 Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(loc = 'upper right') # 우측 상단에 label 표시
plt.grid()  # 격자표시
plt.show()

