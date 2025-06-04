import numpy as np

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score, mean_squared_error

# 1.
datasets = load_diabetes()
x = datasets.data   # (442, 10)
y = datasets.target # (442, )


###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myEpochs = 1000
myBatch = 64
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
model.add(Dense(128, input_dim = 10))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(32, activation = 'relu'))
model.add(Dense(16, activation = 'relu'))
model.add(Dense(1))

model.compile(loss = 'mse', optimizer = 'adam')

from tensorflow.keras.callbacks import EarlyStopping
es = EarlyStopping(
    monitor = 'val_loss',
    mode = 'min',   # 최대값 : max, 알아서 찾아줘 : auto
    patience = 10,
    restore_best_weights = False,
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
plt.title('당뇨병 Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend(loc = 'upper right') # 우측 상단에 label 표시
plt.grid()  # 격자표시
plt.show()

# myEpochs : 1000, myBatch_size : 64, loss : 3192.02246094, r2 : 0.39987451, max_r2 : 0.00000000
# RMSE :  56.4979885856495
# rand_state :  55

# True
# 27
# myEpochs : 1000, myBatch_size : 64, loss : 2960.45312500, r2 : 0.44341142, max_r2 : 0.00000000
# RMSE :  54.41004636402886
# rand_state :  55

# False
# 32
# myEpochs : 1000, myBatch_size : 64, loss : 2968.83300781, r2 : 0.44183598, max_r2 : 0.00000000
# RMSE :  54.486996864771825
# rand_state :  55
