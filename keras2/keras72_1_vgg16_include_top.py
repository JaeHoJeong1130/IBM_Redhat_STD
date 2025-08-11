import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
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

model = VGG16(weights='imagenet',
              include_top=True,             # True:default
              input_shape=(224, 224, 3),    # 224 224 3 이 디폴트인데, 더 작은 사이즈 주고싶으면 include_top=False
              )


model.summary()

# 1. inpuy_shape를 우리가 훈련 시킬 데이터의 shape로 수정
# 2. FC layer 없어짐 (직접 아래에 fc layer 붙여주면 됨)


################ 실습 #####################
# 비교할거
# 1. 이전의 본인이 한 최상의 결과가
# 2. 가중치 미동결, trainable=True
# 3. 가중치 동결, trainable=False
# 4. 시간까지 비교하기
# 5. Flatten 과 GAP 비교

##########################################
# cifar10
# cifar100
# horse
# rps
# kaggle cat dog
# man women
##########################################
