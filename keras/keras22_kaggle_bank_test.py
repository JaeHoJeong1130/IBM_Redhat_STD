# https://www.kaggle.com/competitions/playground-series-s4e1/

import numpy as np
import pandas as pd
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score
from tensorflow.keras.callbacks import EarlyStopping


from tensorflow.keras.layers import Dropout
from imblearn.over_sampling import SMOTE

# 1. 데이터
path = "./_data/kaggle/bank/"

train_csv = pd.read_csv(path + "train.csv", index_col=0)    # [165034 rows x 13 columns]
test_csv = pd.read_csv(path + "test.csv", index_col=0)      # [110023 rows x 12 columns]
submission_csv = pd.read_csv(path + "sample_submission.csv")


# print(train_csv)
# print(test_csv)
# print(train_csv.head())
# print(train_csv.tail())
# print(train_csv.head(10))

# print(train_csv.isna().sum()) # 문제없음
# print(test_csv.isna().sum()) # 문제없음

# print(train_csv.columns)
# ['CustomerId', 'Surname', 'CreditScore ', 'Geography ', 'Gender ', 'Age',
#        'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard ', 'IsActiveMember ?',
#        'EstimatedSalary', 'Exited']

# 문자 데이터 수치화!!!
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
train_csv['Geography', 'Gender'] = le.fit_transform(train_csv['Geography', 'Gender'])

print(train_csv)

