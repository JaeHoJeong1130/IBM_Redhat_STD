import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

# 1. data
path = './_data/kaggle/bike/'

train_csv = pd.read_csv(path + 'train.csv')
new_test_csv = pd.read_csv(path + 'a.csv', index_col = 0)
submission_csv = pd.read_csv(path + 'sampleSubmission.csv') # 여긴 데이트 타임 안빼는걸로

######################### 데이트타임 활용 ######################################
train_csv['datetime'] = pd.to_datetime(train_csv['datetime'])
train_csv['hour'] =  train_csv['datetime'].dt.hour
# train_csv['day'] =  train_csv['datetime'].dt.day
# train_csv['month'] =  train_csv['datetime'].dt.month
train_csv = train_csv.drop(columns=['datetime'])

# test_csv는 이미 데이트타임 작업해줬음

##################### x, y 분리 #########################
x = train_csv.drop(['count'], axis = 1) # (10886, ??)
y = train_csv['count'] # (10886, )

###################### 변수 선언 ############################
num = 5
myRand = 55
maxRand = 0
myEpochs = 300
myBatch = 64
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
count = 0

######################################찾은 랜덤으로 제일 좋은 값 구하기####################################################################
while rmse > num:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.1,
        random_state=myRand
    )

    # 2. 모델구성 // 맹그러바
    model = Sequential()
    model.add(Dense(128, input_dim = 11, activation = 'relu'))
    model.add(Dense(64, activation = 'relu'))
    model.add(Dense(64, activation = 'relu'))
    model.add(Dense(32, activation = 'relu'))
    model.add(Dense(16, activation = 'relu'))
    model.add(Dense(1, activation = 'relu'))
    
    model.compile(loss = 'mse', optimizer = 'adam')
    
    epochCount += myEpochs
    model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch, verbose = 0)
    loss = model.evaluate(x_test, y_test)
    result = model.predict(([x_test]))
    r2 = r2_score(y_test, result)
    
    if r2 < 0: # 훈련 값 잘못됐으면 다시 훈련
        print('BAD TRAIN')
        continue
    
    if maxR2 < r2:
        maxR2 = r2
         
    print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")
    
    rmse = RMSE(y_test, result)
    print('RMSE : ', rmse)
    print('rand_state : ', myRand)
    
    count = count + 1
    lossAVG = (lossAVG * (count - 1) + loss) / count
    print('loss AVG : ', lossAVG)
    

######################### 파일 맹글기 ###########################

y_submit = model.predict(new_test_csv)

submission_csv['count'] = y_submit

submission_csv.to_csv(path + 'submission_csv_0522_11.csv', index=False)
