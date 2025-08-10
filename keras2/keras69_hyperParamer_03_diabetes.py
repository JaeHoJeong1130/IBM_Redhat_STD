# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import sklearn as sk
import time
import tensorflow as tf

from tensorflow.python.keras.models import Sequential
from tensorflow.python.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score, mean_squared_error

from tensorflow.keras.callbacks import EarlyStopping, ModelChechPoint
from tensorflow.keras.callbacks import ReduceLROnPlateau

# 1. data
datasets = load_diabetes()
x = datasets.data   # (20640, 8)
y = datasets.target # (20640, )

###################### 변수 선언 ############################
num = 70
myRand = 55
maxRand = 0
myEpochs = 100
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

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
# scaler = StandardScaler()
# scaler = MaxAbsScaler()
scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

from tensorflow.keras.optimizers import Adam, Adagrad, SGD, RMSProp

# 2. 모델구성 // 맹그러바
def build_model(drop=0.5, optimizer='adam', activation='relu',
                node1=128, node2=64, node3=32, node4=16, node5=8, lr=0.001):
    inputs = Input(shape(10,), name='inputs')
    x = Dense(node1, activation=activation, name='hidden1')(inputs)
    x = Dropout(drop)(x)
    x = Dense(node2, activation=activation, name='hidden2')(x)
    x = Dropout(drop)(x)
    x = Dense(node3, activation=activation, name='hidden3')(x)
    x = Dropout(drop)(x)
    x = Dense(node4, activation=activation, name='hidden4')(x)
    x = Dense(node5, activation=activation, name='hidden5')(x)
    outputs = Dense(1, activation='linear', name='outputs')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    model.compile(optimizer=optimizer, metrics=['mae'], loss='mse')
    return model
    
def create_hyperparameter():
    batchs = [32, 16, 8, 1, 64]
    optimizers = ['adam', 'rmsprop', 'adadelta']
    dropouts = [0.2, 0.3, 0.4, 0.5]
    activations = ['relu', 'elu', 'selu', 'linear']
    node1 = [128, 64, 32, 16]
    node2 = [128, 64, 32, 16]
    node3 = [128, 64, 32, 16]
    node4 = [128, 64, 32, 16]
    node5 = [128, 64, 32, 16, 8]
    return {
        'batch_size' : batchs,
        'optimizers' : optimizers,
        'dropouts' : dropouts,
        'activations' : activations,
        'node1' : node1,
        'node2' : node2,
        'node3' : node3,
        'node4' : node4,
        'node5' : node5,
    }

hyperparameters = create_hyperparameter()

# 3. 컴파일, 훈련
from sklearn.model_selection import RandomizedSearchCV
from tensorflow.keras.wrappers.scikit_learn import KerasRegressor
keras_model = KerasRegressor(build_fn=build_model, verbose=1)
model = RandomizedSearchCV(build_model, hyperparameters, cv=5,
                           n_iter=10,
                           verbose=1,
                           )

es = EarlyStopping(monitor='val_loss', mode='min',
                    patience=20, verbose=1,
                    restore_best_weights=True,
                    )
rlr = ReduceLROnPlateau(monitor='val_loss', mode='auto',
                        patience=10, verbose=1,
                        factor=0.5, # 러닝레이트 줄이는 비율
                        )


hist = model.fit(x_train, y_train, epochs = myEpochs, batch_size = myBatch,
                verbose = 0,
                validation_split = 0.2,
                callbacks = [es, rlr]
                )

results = model.evaluate(x_test, y_test)
print('loss :', results)
        
        


