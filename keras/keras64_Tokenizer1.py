from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.utils import to_categorical

text = '오늘도 못생기고 영어를 디게 디게 디게 못 하는 이샥이는 재미없는 개그를 '\
    '마구 마구 마구 마구 하면서 땃짓을 한다.'

token = Tokenizer()
token.fit_on_texts([text])


# print(token.word_index)

# print(token.word_counts)

x = token.texts_to_sequences([text])
# print(x)
# [[3, 4, 5, 2, 2, 2, 6, 7, 8, 9, 10, 1, 1, 1, 1, 11, 12, 13]]

x_1 = np.array(token.texts_to_sequences([text]))

# 1. sklearn
onehot = OneHotEncoder(sparse=False)
x_sk = onehot.fit_transform(x_1.reshape(-1, 1))

# 2. 판다스
x_pd = pd.get_dummies(x_1.reshape(-1))

# 3. keras
x_keras = to_categorical(x)

print(x_sk)
print(x_pd)
print(x_keras)

