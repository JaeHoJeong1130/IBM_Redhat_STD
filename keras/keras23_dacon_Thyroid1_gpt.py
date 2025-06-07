import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

from imblearn.over_sampling import SMOTE

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.optimizers import Adam

path = './_data/dacon/Thyroid/'

train_csv = pd.read_csv(path + 'train.csv', index_col = 0) # [87159 rows x 15 columns]
test_csv = pd.read_csv(path + 'test.csv', index_col = 0) # [46204 rows x 14 columns]
submission_csv = pd.read_csv(path + 'sample_submission.csv')

train_csv = train_csv[train_csv['Country'] == 'NGA']
test_csv = test_csv[test_csv['Country'] == 'NGA']


le = LabelEncoder()
train_csv['Gender'] = le.fit_transform(train_csv['Gender'])
train_csv['Race'] = le.fit_transform(train_csv['Race'])
train_csv['Family_Background'] = le.fit_transform(train_csv['Family_Background'])
train_csv['Radiation_History'] = le.fit_transform(train_csv['Radiation_History'])
train_csv['Iodine_Deficiency'] = le.fit_transform(train_csv['Iodine_Deficiency'])
train_csv['Smoke'] = le.fit_transform(train_csv['Smoke'])
train_csv['Weight_Risk'] = le.fit_transform(train_csv['Weight_Risk'])
train_csv['Diabetes'] = le.fit_transform(train_csv['Diabetes'])

test_csv['Gender'] = le.fit_transform(test_csv['Gender'])
test_csv['Race'] = le.fit_transform(test_csv['Race'])
test_csv['Family_Background'] = le.fit_transform(test_csv['Family_Background'])
test_csv['Radiation_History'] = le.fit_transform(test_csv['Radiation_History'])
test_csv['Iodine_Deficiency'] = le.fit_transform(test_csv['Iodine_Deficiency'])
test_csv['Smoke'] = le.fit_transform(test_csv['Smoke'])
test_csv['Weight_Risk'] = le.fit_transform(test_csv['Weight_Risk'])
test_csv['Diabetes'] = le.fit_transform(test_csv['Diabetes'])

print('=============================================================')
print(train_csv['Gender'].value_counts())
print(train_csv['Country'].value_counts())
print(train_csv['Race'].value_counts())
print(train_csv['Family_Background'].value_counts())
print(train_csv['Radiation_History'].value_counts())
print(train_csv['Iodine_Deficiency'].value_counts())
print(train_csv['Smoke'].value_counts())
print(train_csv['Weight_Risk'].value_counts())
print(train_csv['Diabetes'].value_counts())

print('=============================================================')

print(test_csv['Gender'].value_counts())
print(test_csv['Country'].value_counts())
print(test_csv['Race'].value_counts())
print(test_csv['Family_Background'].value_counts())
print(test_csv['Radiation_History'].value_counts())
print(test_csv['Iodine_Deficiency'].value_counts())
print(test_csv['Smoke'].value_counts())
print(test_csv['Weight_Risk'].value_counts())
print(test_csv['Diabetes'].value_counts())
