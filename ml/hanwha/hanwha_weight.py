import numpy as np
import pandas as pd
import tensorflow as tf
import datetime
import os
import joblib # 스케일러 로드를 위해 joblib 추가

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Activation, GRU
from sklearn.preprocessing import MinMaxScaler

# 주의: 훈련 코드와 정확히 동일한 함수들이 필요합니다.
# ==================================================================================
# 1. 데이터 전처리 함수
# ==================================================================================
def preprocess_data(file_path):
    print(f"\n[{os.path.basename(file_path)}] 데이터 전처리를 시작합니다.")
    df = pd.read_csv(file_path, encoding='cp949')
    df['일자'] = pd.to_datetime(df['일자'])
    df = df.sort_values(by='일자', ascending=True).reset_index(drop=True)
    df = df.set_index('일자')
    
    def transform_daebi(value):
        s_value = str(value).replace(',', '')
        if pd.isna(value) or s_value in ['nan', '0', '']: return 0.0
        sign = 1.0; numeric_part = s_value
        if s_value.startswith('▲'): numeric_part = s_value[1:]
        elif s_value.startswith('▼'): sign = -1.0; numeric_part = s_value[1:]
        if not numeric_part: return 0.0
        try: return sign * float(numeric_part)
        except ValueError: return 0.0

    if '대비' in df.columns: df['대비'] = df['대비'].apply(transform_daebi)
    for col in df.columns:
        if df[col].dtype == 'object':
            try: df[col] = df[col].str.replace(',', '').astype(float)
            except (AttributeError, ValueError): df = df.drop(columns=[col])
    df = df.interpolate(method='linear')
    return df

# ==================================================================================
# 2. 모델 생성 함수
# ==================================================================================
def build_gru_model(input_shape):
    """훈련 때와 정확히 동일한 구조의 모델을 생성해야 합니다."""
    inputs = Input(shape=input_shape)
    x = GRU(64, activation='relu', return_sequences=True)(inputs)
    x = GRU(32, activation='relu')(x)
    x = Dense(128)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.5)(x)
    x = Dense(64)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.3)(x)
    outputs = Dense(1)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==================================================================================
# 3. 메인 실행 로직 (가중치/스케일러 로드 및 예측)
# ==================================================================================
if __name__ == '__main__':
    # --- 경로 설정 ---
    HANWHA_PATH = '/home/jjh/Project/_data/hanwha/hanwhaaerospace250711.csv'
    SAMSUNG_PATH = '/home/jjh/Project/_data/hanwha/삼성전자250711.csv'
    SUBMIT_PATH = '/home/jjh/Project/_data/hanwha/'
    TIMESTEPS = 20
    
    # 불러올 파일 경로
    WEIGHTS_PATH = os.path.join(SUBMIT_PATH, 'hanwha_model_weights.h5')
    SCALER_PATH = os.path.join(SUBMIT_PATH, 'hanwha_scaler.joblib')

    # --- 파일 존재 여부 확인 ---
    if not os.path.exists(WEIGHTS_PATH) or not os.path.exists(SCALER_PATH):
        print(f"필수 파일이 존재하지 않습니다. 다음 파일들이 있는지 확인해주세요:")
        print(f"   - 가중치 파일: {WEIGHTS_PATH}")
        print(f"   - 스케일러 파일: {SCALER_PATH}")
        print("   -> 훈련(training) 코드를 먼저 실행하여 파일을 생성해야 합니다.")
        exit()

    # --- 데이터 준비 (훈련 코드와 동일한 로직) ---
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

    print(f"\n--- 저장된 스케일러 로딩: {SCALER_PATH} ---")
    scaler_step1 = joblib.load(SCALER_PATH)
    # 훈련 때와 동일한 방식으로 스케일링 (transform만 사용)
    scaled_data_step1 = scaler_step1.transform(final_df_step1)
    y_target_index_step1 = final_df_step1.columns.get_loc(target_col)
    
    x_predict_11th = scaled_data_step1[-TIMESTEPS:].reshape(1, TIMESTEPS, -1)

    print(f"\n--- 모델 구조 생성 및 가중치 로딩: {WEIGHTS_PATH} ---")
    model = build_gru_model(input_shape=(x_predict_11th.shape[1], x_predict_11th.shape[2]))
    model.load_weights(WEIGHTS_PATH)
    
    print("\n--- 로드된 모델로 7월 11일 시가 예측 ---")
    scaled_pred_11th = model.predict(x_predict_11th)
    
    dummy_array_11th = np.zeros((1, scaled_data_step1.shape[1]))
    dummy_array_11th[:, y_target_index_step1] = scaled_pred_11th
    pred_11th = scaler_step1.inverse_transform(dummy_array_11th)[:, y_target_index_step1]
    
    actual_11th = hanwha_df_orig['시가'][-1]
    print(f"7월 11일 실제 시가: {actual_11th:,.0f} 원")
    print(f"7월 11일 예측 시가: {pred_11th[0]:,.0f} 원")

    # --- 예측 2단계 (로직 동일) ---
    print("\n" + "="*50)
    print("### 예측 2단계: 2025년 7월 14일(월) 시가 예측 ###")
    print("="*50)
    
    new_hanwha_row = hanwha_df_orig.iloc[-1:].copy()
    new_hanwha_row['시가'] = pred_11th[0]
    hanwha_df_step2 = pd.concat([hanwha_df_orig[:-1], new_hanwha_row])

    hanwha_df_step2.columns = [f"{col}_한화" for col in hanwha_df_step2.columns]
    merged_df_step2 = pd.merge(hanwha_df_step2, samsung_df_for_merge, left_index=True, right_index=True, how='outer')
    merged_df_step2.interpolate(method='linear', inplace=True)
    merged_df_step2.fillna(method='ffill', inplace=True)
    merged_df_step2.fillna(method='bfill', inplace=True)

    final_df_step2 = merged_df_step2[other_cols + [target_col]]

    # 여기서도 새로운 스케일러를 fit하는 것이 아니라, 임시로 생성하여 사용
    scaler_step2 = MinMaxScaler()
    scaled_data_step2 = scaler_step2.fit_transform(final_df_step2)
    
    x_predict_14th = scaled_data_step2[-TIMESTEPS:].reshape(1, TIMESTEPS, -1)
    
    scaled_pred_14th = model.predict(x_predict_14th)

    dummy_array_14th = np.zeros((1, scaled_data_step2.shape[1]))
    dummy_array_14th[:, final_df_step2.columns.get_loc(target_col)] = scaled_pred_14th
    final_prediction = scaler_step2.inverse_transform(dummy_array_14th)[:, final_df_step2.columns.get_loc(target_col)]

    # --- 최종 결과 출력 ---
    print("\n" + "*"*50)
    print(f"최종 예측된 2025년 7월 14일 한화에어로스페이스 시가: {final_prediction[0]:,.0f} 원")
    print("*"*50)
