from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from tensorflow.keras.utils import to_categorical

text1 = '오늘도 못생기고 영어를 디게 디게 디게 못 하는 이샥이는 재미없는 개그를 \
        마구 마구 마구 마구 하면서 땃짓을 한다.'
    
text2 = '오늘도 박석사가 자아를 디게 디게 찾아냈다. 상진이는 마구 마구 딴짓을 한다. \
        재현은 못생기고 재미없는 딴짓을 한다.'
    
token = Tokenizer()
token.fit_on_texts([text1, text2])


# print(token.word_index)

# print(token.word_counts)

x = token.texts_to_sequences([text1, text2])
# print(x)
# [[4, 5, 8, 2, 2, 2, 9, 10, 11, 6, 12, 1, 1, 1, 1, 13, 14, 3], [4, 15, 16, 2, 2, 17, 18, 1, 1, 7, 3, 19, 5, 6, 7, 3]]

x = np.array(x)

x = np.concatenate(x)
# print(x)
# [ 4  5  8  2  2  2  9 10 11  6 12  1  1  1  1 13 14  3  4 15 16  2  2 17
#  18  1  1  7  3 19  5  6  7  3]

# # 1. sklearn
# onehot = OneHotEncoder(sparse=False)
# x_sk = onehot.fit_transform(x_1.reshape(-1, 1))

# # 2. 판다스
# x_pd = pd.get_dummies(x_1.reshape(-1))

# # 3. keras
# x_keras = to_categorical(x)

# print(x_sk)
# print(x_pd)
# print(x_keras)

