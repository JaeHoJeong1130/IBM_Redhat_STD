# https://www.kaggle.com/competitions/dogs-vs-cats-redux-kernels-edition/data

import numpy as np
import pandas as pd
import math
import time

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Conv2D, Flatten, Dropout, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

###############################################################################
################################# 변수 선언 ####################################
num = 0.5
myRand = 190
maxRand = 0
# myDim = x.shape[1]
myEpochs = 111111
myBatch = 32
loss = float('inf')
lossAVG = 0
epochCount = 0
r2 = 0
maxR2 = 0
rmse = float('inf')
minRmse = float('inf')
accScore = 0
MaxAccScore = 0
myPatience = 100
count = 0
IGBatch = 2

path = 'c:/study2505/_save/keras46/men_women/'

model = load_model(path + '0616_1616model_weights.h5')

###############################################################################
################################ 평가 및 예측 ###################################
path = 'c:/study2505/_data/image/me/'

test = np.load(path + "keras47_me100.npy")
test = test/255.
test_predict = model.predict(test)

print(test_predict)

# [[0.3401023]]
