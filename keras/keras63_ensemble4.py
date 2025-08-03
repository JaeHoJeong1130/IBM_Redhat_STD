import time
import numpy as np

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Input, BatchNormalization, Dropout, Activation
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.metrics import mae

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

###################### 변수 선언 ############################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 999999
myBatch = 16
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

# 1. 데이터
# 삼성전자 종가, 하이닉스 종가
x_datasets = np.array([range(100), range(301, 401)]).T # (100, 2)

# 화성의 화씨 온도
y1 = np.array(range(2001, 2101)) # (100,)
# 비트코인 가격
y2 = np.array(range(13001, 13101)) # (100,)

x_train, x_test, y1_train, y1_test, y2_train, y2_test = train_test_split(
    x_datasets, y1, y2,
    test_size = 0.3, random_state=333,
)


# 2-1 모델
input1 = Input(shape = (2, ))
dense1 = Dense(10, activation = 'relu', name = 'ibm1')(input1)
dense2 = Dense(20, activation = 'relu', name = 'ibm2')(dense1)
dense3 = Dense(30, activation = 'relu', name = 'ibm3')(dense2)
dense4 = Dense(40, activation = 'relu', name = 'ibm4')(dense3)
output1 = Dense(50, activation = 'relu', name = 'ibm5')(dense4) # 아웃풋이라 했지만, 얘 또한 히든이된다
# model1 = Model(inputs = input1, outputs = output1)
# model1.summary()

# 2-3 모델 합치기
# from tensorflow.keras.layers.merge import concatenate, Concatenate
from tensorflow.python.keras.layers.merge import concatenate, Concatenate

merge1 = Concatenate(name = 'mg1')
merge2 = merge1([output1])
merge3 = Dense(40, activation = 'relu', name = 'mg2')(merge2)
middle_output = Dense(20, activation = 'relu', name = 'last')(merge3)

# 2-4
last_output1 = Dense(1, name = 'last1')(middle_output)
last_output2 = Dense(1, name = 'last2')(middle_output)

model = Model(inputs = [input1], outputs = [last_output1, last_output2])

# custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.00005)
model.compile(loss='mse',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=[mae]
            )


es1 = EarlyStopping(monitor='loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

hist = model.fit(x = [x_train], y = [y1_train, y2_train],
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 callbacks=[es1],
                )

######################### 평가, 예측 ####################################
results = model.evaluate([x_test], [y1_test, y2_test])

print('loss : ', results)

y_predict = model.predict([x_test])

x1_pred = np.array([range(100, 106), range(400, 406)]).T
# x2_pred = np.array([range(200, 206), range(510, 516), range(249, 255)]).T
# x3_pred = np.array([range(100, 106), range(400, 406), range(177, 183), range(133, 139)]).T

pred = model.predict([x1_pred])
print(pred)

# loss :  [1.5517075553361792e-06, 1.2119610914851364e-07, 1.430511474609375e-06, 0.00027669270639307797, 0.0010091145522892475]
# [array([[2094.393 ],
#        [2097.8718],
#        [2102.651 ],
#        [2107.4302],
#        [2112.209 ],
#        [2116.9888]], dtype=float32), array([[13058.076],
#        [13076.743],
#        [13104.681],
#        [13132.616],
#        [13160.554],
#        [13188.491]], dtype=float32)]
