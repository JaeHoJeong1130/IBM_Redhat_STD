import numpy as np
import pandas as pd
import tensorflow as tf
import datetime
import os
import joblib # 스케일러 저장을 위해 joblib 추가

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Activation, GRU
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

# ==================================================================================
# 1. 데이터 전처리 함수
# ==================================================================================
def preprocess_data(file_path):
    print(f"\n[{os.path.basename(file_path)}] 데이터 전처리를 시작합니다.")
    df = pd.read_csv(file_path, encoding='cp949')
    df['일자'] = pd.to_datetime(df['일자'])
    df = df.sort_values(by='일자', ascending=True).reset_index(drop=True)
    df = df.set_index('일자')
    
    def transform_data(value):
        s_value = str(value).replace(',', '')
        if pd.isna(value) or s_value in ['nan', '0', '']: return 0.0
        sign = 1.0; numeric_part = s_value
        if s_value.startswith('▲'): numeric_part = s_value[1:]
        elif s_value.startswith('▼'): sign = -1.0; numeric_part = s_value[1:]
        if not numeric_part: return 0.0
        try: return sign * float(numeric_part)
        except ValueError: return 0.0

    if '대비' in df.columns: df['대비'] = df['대비'].apply(transform_data)
    for col in df.columns:
        if df[col].dtype == 'object':
            try: df[col] = df[col].str.replace(',', '').astype(float)
            except (AttributeError, ValueError): df = df.drop(columns=[col])
    df = df.interpolate(method='linear')
    return df

# ==================================================================================
# 2. 시계열 데이터 생성 함수
# ==================================================================================
def create_timeseries_data(dataset, timesteps, y_target_index):
    data_list = []
    for i in range(len(dataset) - timesteps):
        subset_x = dataset[i : (i + timesteps)]
        subset_y = dataset[i + timesteps, y_target_index]
        data_list.append([subset_x, subset_y])
    x = np.array([item[0] for item in data_list])
    y = np.array([item[1] for item in data_list])
    x_predict = dataset[-timesteps:].reshape(1, timesteps, -1)
    return x, y, x_predict

# ==================================================================================
# 3. 모델 생성 함수
# ==================================================================================
def build_gru_model(input_shape):
    inputs = Input(shape=input_shape)
    x = GRU(64, activation='relu', return_sequences=True)(inputs)
    x = GRU(32, activation='relu')(x)
    x = Dense(128)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.5)(x)
    x = Dense(64)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.3)(x)
    outputs = Dense(1)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==================================================================================
# 4. 메인 실행 로직 (저장 기능 추가)
# ==================================================================================
if __name__ == '__main__':
    HANWHA_PATH = '/home/jjh/Project/_data/hanwha/hanwhaaerospace250711.csv'
    SAMSUNG_PATH = '/home/jjh/Project/_data/hanwha/삼성전자250711.csv'
    SUBMIT_PATH = '/home/jjh/Project/_data/hanwha/'
    TIMESTEPS = 20
    
    hanwha_df_orig = preprocess_data(HANWHA_PATH)
    samsung_df_orig = preprocess_data(SAMSUNG_PATH)

    print("\n" + "="*50)
    print("### 예측 1단계: 2025년 7월 11일(금) 시가 예측 ###")
    print("="*50)

    hanwha_df_step1 = hanwha_df_orig[:-1]
    
    hanwha_df_step1.columns = [f"{col}_한화" for col in hanwha_df_step1.columns]
    samsung_df_for_merge = samsung_df_orig.copy()
    samsung_df_for_merge.columns = [f"{col}_삼성" for col in samsung_df_for_merge.columns]
    
    merged_df_step1 = pd.merge(hanwha_df_step1, samsung_df_for_merge, left_index=True, right_index=True, how='outer')
    merged_df_step1.interpolate(method='linear', inplace=True)
    merged_df_step1.fillna(method='ffill', inplace=True)
    merged_df_step1.fillna(method='bfill', inplace=True)
    
    target_col = '시가_한화'
    other_cols = [col for col in merged_df_step1.columns if col != target_col]
    final_df_step1 = merged_df_step1[other_cols + [target_col]]

    scaler_step1 = MinMaxScaler()
    scaled_data_step1 = scaler_step1.fit_transform(final_df_step1)
    y_target_index_step1 = final_df_step1.columns.get_loc(target_col)
    
    x, y, x_predict_11th = create_timeseries_data(scaled_data_step1, TIMESTEPS, y_target_index_step1)

    print("\n--- 7월 10일까지 데이터로 모델 훈련 ---")
    model = build_gru_model(input_shape=(x.shape[1], x.shape[2]))
    model.compile(loss='mse', optimizer='adam')
    es = EarlyStopping(monitor='loss', mode='min', patience=50, restore_best_weights=True)
    model.fit(x, y, epochs=500, batch_size=64, callbacks=[es], verbose=2)
    
    # 가중치 및 스케일러 저장
    WEIGHTS_PATH = os.path.join(SUBMIT_PATH, 'hanwha_model_weights.h5')
    SCALER_PATH = os.path.join(SUBMIT_PATH, 'hanwha_scaler.joblib')
    model.save_weights(WEIGHTS_PATH)
    joblib.dump(scaler_step1, SCALER_PATH) # 훈련에 사용된 scaler_step1 저장
    
    scaled_pred_11th = model.predict(x_predict_11th)
    
    dummy_array_11th = np.zeros((1, scaled_data_step1.shape[1]))
    dummy_array_11th[:, y_target_index_step1] = scaled_pred_11th
    pred_11th = scaler_step1.inverse_transform(dummy_array_11th)[:, y_target_index_step1]
    
    actual_11th = hanwha_df_orig['시가'][-1]
    print(f"7월 11일 실제 시가: {actual_11th:,.0f} 원")
    print(f"7월 11일 예측 시가: {pred_11th[0]:,.0f} 원")

    print("\n" + "="*50)
    print("### 예측 2단계: 2025년 7월 14일(월) 시가 예측 ###")
    print("="*50)

    print("\n--- 데이터 증강: 예측값으로 7월 11일 가상 데이터 생성 ---")
    new_hanwha_row = hanwha_df_orig.iloc[-1:].copy()
    new_hanwha_row['시가'] = pred_11th[0]
    hanwha_df_step2 = pd.concat([hanwha_df_orig[:-1], new_hanwha_row])

    hanwha_df_step2.columns = [f"{col}_한화" for col in hanwha_df_step2.columns]
    merged_df_step2 = pd.merge(hanwha_df_step2, samsung_df_for_merge, left_index=True, right_index=True, how='outer')
    merged_df_step2.interpolate(method='linear', inplace=True)
    merged_df_step2.fillna(method='ffill', inplace=True)
    merged_df_step2.fillna(method='bfill', inplace=True)

    final_df_step2 = merged_df_step2[other_cols + [target_col]]

    scaler_step2 = MinMaxScaler()
    scaled_data_step2 = scaler_step2.fit_transform(final_df_step2)
    
    x_predict_14th = scaled_data_step2[-TIMESTEPS:].reshape(1, TIMESTEPS, -1)
    
    print("\n--- 증강된 데이터셋으로 7월 14일 시가 예측 ---")
    scaled_pred_14th = model.predict(x_predict_14th)

    dummy_array_14th = np.zeros((1, scaled_data_step2.shape[1]))
    dummy_array_14th[:, final_df_step2.columns.get_loc(target_col)] = scaled_pred_14th
    final_prediction = scaler_step2.inverse_transform(dummy_array_14th)[:, final_df_step2.columns.get_loc(target_col)]

    print("\n" + "*"*50)
    print(f"최종 예측된 2025년 7월 14일 한화에어로스페이스 시가: {final_prediction[0]:,.0f} 원")
    print("*"*50)

    date_str = datetime.datetime.now().strftime("%m%d_%H%M")
    try:
        submission_csv = pd.read_csv(os.path.join(SUBMIT_PATH, 'sample_submit.csv'))
    except FileNotFoundError:
        submission_csv = pd.DataFrame({'일자': [pd.to_datetime('today').strftime('%Y-%m-%d')], '시가': [0]})
    submission_csv['시가'] = np.round(final_prediction)
    myFilepath = os.path.join(SUBMIT_PATH, f'정재호_14일예측_{date_str}.csv')
    submission_csv.to_csv(myFilepath, index=False)
    
    print(f"\n최종 제출 파일이 '{myFilepath}' 경로에 저장되었습니다.")
