import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
import tensorflow as tf
import random

# conda install openssl
# import ssl
# print(ssl.OPENSSL_VERSION)

SEED = 333
random.seed(SEED)
np.random.seed(SEED)

from tensorflow.keras.applications import VGG16, VGG19, ResNet50V2, ResNet101
from tensorflow.keras.applications import ResNet152, ResNet152V2, DenseNet121, DenseNet169
from tensorflow.keras.applications import DenseNet201, InceptionV3, InceptionResNetV2

vgg16 = VGG16(weights='imagenet',
              include_top=True,             # True:default
              input_shape=(224, 224, 3),    # 224 224 3 이 디폴트인데, 더 작은 사이즈 주고싶으면 include_top=False
              )

vgg16.trainable = False

model = Sequential()
model.add(vgg16)
model.add(Flatten())
model.add(Dense(100))
model.add(Dense(100))
model.add(Dense(10, activation='softmax'))

######################################################
# 1. 전체 동결
# model.trainable = False

# 2. 전체 동결2
# for layer in model.layers:
#     layer.trainable = False
    
# 3. 부분 동결
model.layers[2].trainable = False

print(len(model.weights))
print(len(model.trainable_weights))


import pandas as pd
pd.set_option('max_colwidth', 20) # None 길이 다나옴, 20 : 20개만 나옴
layers = [(layer, layer.name, layer.trainable) for layer in model.layers]

results = pd.DataFrame(layers, columns=['Layer Type', 'Layer Name', 'Layer Tranable'])
print(results)

#             Layer Type Layer Name  Layer Tranable
# 0  <keras.src.engin...      vgg16           False
# 1  <keras.src.layer...    flatten            True
# 2  <keras.src.layer...      dense           False
# 3  <keras.src.layer...    dense_1            True
# 4  <keras.src.layer...    dense_2            True
