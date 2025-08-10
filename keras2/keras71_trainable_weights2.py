import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf
import random

seed = 111
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
print(tf.__version__)
x=np.array([1])
y=np.array([1])

model = Sequential()
model.add(Dense(3, input_dim=1))
model.add(Dense(2))
model.add(Dense(1))

########################### 동결 ############################
model.trainable = False     # 동결 O
model.trainable = True      # 동결 X default ★★★★★


