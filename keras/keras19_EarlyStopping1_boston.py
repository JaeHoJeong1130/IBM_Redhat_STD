import sklearn as sk
from sklearn.datasets import load_boston
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# 1. data
dataset = load_boston()

x = dataset.data  # (506, 13)
y = dataset.target  # (506, )

###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myEpochs = 300
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
count = 0

###################### 시작 ############################
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.1,
    random_state=myRand
)

# 2. 모델구성 // 맹그러바
model = Sequential()
model.add(Dense(128, input_dim = 13))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = 10,
    restore_best_weights = True,
)

hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                 verbose = 2,
                 validation_split = 0.2,
                 callbacks = [es])

loss = model.evaluate(x_test, y_test)
result = model.predict(([x_test]))
r2 = r2_score(y_test, result)
        
print(f"myEpochs : {myEpochs}, myBatch_size : {myBatch}, loss : {loss:.8f}, r2 : {r2:.8f}, max_r2 : {maxR2:.8f}")

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_test, result)
print('RMSE : ', rmse)
print('rand_state : ', myRand)


###################### 그리기 ############################
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'  # 윈도우라면

# print(hist.history['loss'])
plt.figure(figsize=(10, 5))
plt.plot(hist.history['loss'], c='red', label = 'loss') # y값만 넣으면 시간 순으로 그림 그림
plt.plot(hist.history['val_loss'], c='blue', label = 'val_loss')
plt.title('보스턴 Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(loc = 'upper right') # 우측 상단에 label 표시
plt.grid()  # 격자표시
plt.show()


# myEpochs : 300, myBatch_size : 32, loss : 11.25691509, r2 : 0.84605131, max_r2 : 0.00000000
# RMSE :  3.355132479264828
# rand_state :  55

# True
# Epoch 68/100
# myEpochs : 300, myBatch_size : 32, loss : 10.68102551, r2 : 0.85392718, max_r2 : 0.00000000
# RMSE :  3.268183158632719
# rand_state :  55

# False
# Epoch 55/100
# myEpochs : 300, myBatch_size : 32, loss : 10.00912571, r2 : 0.86311597, max_r2 : 0.00000000
# RMSE :  3.1637202382142102
# rand_state :  55
