import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_squared_error

path = 'C:/study2505/_data/kaggle/jena/'

학생csv = "jena_JeongJaeHo_submit.csv"

datasets = pd.read_csv(path + 'jena_climate_2009_2016.csv', index_col=0)

y_정답 = datasets.iloc[-144:, -1]

학생꺼 = pd.read_csv(path + 학생csv, index_col=0)

def RMSE(y_test, y_predict):
    return np.sqrt(mean_squared_error(y_test, y_predict))

rmse = RMSE(y_정답, 학생꺼)
print("RMSE : ", rmse)

# RMSE :  54.86547143923946
# 54.87
