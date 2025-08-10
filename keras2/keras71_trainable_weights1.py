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
x=np.array([1,2,3,4,5])
y=np.array([1,2,3,4,5])

model = Sequential()
model.add(Dense(3, input_dim=1))
model.add(Dense(2))
model.add(Dense(1))

# model.summary()
# _________________________________________________________________
#  Layer (type)                Output Shape              Param #   
# =================================================================
#  dense (Dense)               (None, 3)                 6

#  dense_1 (Dense)             (None, 2)                 8

#  dense_2 (Dense)             (None, 1)                 3

# =================================================================
# Total params: 17
# Trainable params: 17
# Non-trainable params: 0
# _________________________________________________________________

print('========================================')
print(model.weights) 
print('========================================')
# [<tf.Variable 'dense/kernel:0' shape=(1, 3) dtype=float32, numpy=
# array([[0.02689683, 0.3991047 , 0.81457055]], dtype=float32)>, 
# <tf.Variable 'dense/bias:0' shape=(3,) dtype=float32, numpy=array([0., 0., 0.], dtype=float32)>, 

# <tf.Variable 'dense_1/kernel:0' shape=(3, 2) dtype=float32, numpy=
# array([[-0.66334295,  1.0890329 ],
#        [-1.0746403 ,  0.7887989 ],
#        [-0.20886594, -0.7971348 ]], dtype=float32)>, 
# <tf.Variable 'dense_1/bias:0' shape=(2,) dtype=float32, numpy=array([0., 0.], dtype=float32)>, 

# <tf.Variable 'dense_2/kernel:0' shape=(2, 1) dtype=float32, numpy=
# array([[-0.9088995 ],
#        [ 0.53127956]], dtype=float32)>, 
# <tf.Variable 'dense_2/bias:0' shape=(1,) dtype=float32, numpy=array([0.], dtype=float32)>]


print(len(model.weights))               # 6
print(len(model.trainable_weights))     # 6

######################### 동결 ############################
model.trainable = False # 동결 ★★★★★
######################### 동결 ############################

print(len(model.weights))               # 6
print(len(model.trainable_weights))     # 0

model.summary()



