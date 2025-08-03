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
x1_datasets = np.array([range(100), range(301, 401)]).T # (100, 2)
# 원유, 환율, 금시세
x2_datasets = np.array([range(101, 201), range(411, 511), range(150, 250)]).transpose() # (100, 3)
x3_datasets = np.array([range(100), range(301, 401), range(77, 177), range(33, 133)]).T

# 화성의 화씨 온도
y1 = np.array(range(2001, 2101)) # (100,)
# 비트코인 가격
y2 = np.array(range(13001, 13101)) # (100,)

x1_train, x1_test, x2_train, x2_test, x3_train, x3_test, y1_train, y1_test, y2_train, y2_test = train_test_split(
    x1_datasets, x2_datasets, x3_datasets, y1, y2,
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

# 2-2 모델
input2 = Input(shape = (3, ))
dense21 = Dense(100, activation = 'relu', name = 'ibm21')(input2)
dense22 = Dense(50, activation = 'relu', name = 'ibm22')(dense21)
output2 = Dense(30, activation = 'relu', name = 'ibm23')(dense22) # 아웃풋이라 했지만, 얘 또한 히든이된다
# model2 = Model(inputs = input2, outputs = output2)
# model2.summary()

# 2-3 모델
input3 = Input(shape = (4, ))
dense31 = Dense(32, activation = 'relu', name = 'ibm31')(input3)
dense32 = Dense(64, activation = 'relu', name = 'ibm32')(dense31)
output3 = Dense(128, activation = 'relu', name = 'ibm33')(dense32) # 아웃풋이라 했지만, 얘 또한 히든이된다

# 2-3 모델 합치기
# from tensorflow.keras.layers.merge import concatenate, Concatenate
from tensorflow.python.keras.layers.merge import concatenate, Concatenate

merge1 = Concatenate(name = 'mg1')
merge2 = merge1([output1, output2, output3])
merge3 = Dense(40, activation = 'relu', name = 'mg2')(merge2)
middle_output = Dense(20, activation = 'relu', name = 'last')(merge3)

# 2-4
last_output1 = Dense(1, name = 'last1')(middle_output)
last_output2 = Dense(1, name = 'last2')(middle_output)

model = Model(inputs = [input1, input2, input3], outputs = [last_output1, last_output2])

# custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.00005)
model.compile(loss='mse',
            # optimizer=custom_optimizer,
            optimizer = 'adam',
            metrics=[mae]
            )


es1 = EarlyStopping(monitor='loss', mode='min', verbose=1,
                   patience=esPatience, restore_best_weights=True)

hist = model.fit(x = [x1_train, x2_train, x3_train], y = [y1_train, y2_train],
                 epochs=myEpochs,
                 batch_size=myBatch,
                 verbose=2,
                 callbacks=[es1],
                )

######################### 평가, 예측 ####################################
results = model.evaluate([x1_test, x2_test, x3_test], [y1_test, y2_test])

print('loss : ', results)

y_predict = model.predict([x1_test, x2_test, x3_test])

x1_pred = np.array([range(100, 106), range(400, 406)]).T
x2_pred = np.array([range(200, 206), range(510, 516), range(249, 255)]).T
x3_pred = np.array([range(100, 106), range(400, 406), range(177, 183), range(133, 139)]).T

pred = model.predict([x1_pred, x2_pred, x3_pred])
print(pred)

# loss :  [1.2129545439165668e-06, 1.3212363114689651e-07, 1.0808308843479608e-06]
# [array([[2097.6787],
#        [2101.1304],
#        [2104.6   ],
#        [2108.0718],
#        [2111.5425],
#        [2115.013 ]], dtype=float32), array([[13082.808],
#        [13101.972],
#        [13121.172],
#        [13140.372],
#        [13159.57 ],
#        [13178.769]], dtype=float32)]
