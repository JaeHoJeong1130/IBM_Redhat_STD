import numpy as np
import pandas as pd
import tensorflow as tf
import datetime

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, Activation, GRU
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error

# ==================================================================================
# 1. 데이터 전처리 함수 (오류 수정됨)
# ==================================================================================
def preprocess_data(file_path, is_samsung=False):
    """
    주식 데이터를 불러와 전처리하는 함수

    Args:
        file_path (str): CSV 파일 경로
        is_samsung (bool): 삼성전자 데이터인지 여부 (날짜 정렬 방식 다름)

    Returns:
        pd.DataFrame: 전처리된 데이터프레임
        MinMaxScaler: 학습에 사용된 스케일러 객체
    """
    print(f"\n[{file_path.split('/')[-1]}] 데이터 전처리를 시작합니다.")
    
    df = pd.read_csv(file_path, encoding='cp949')
    df['일자'] = pd.to_datetime(df['일자'])
    df = df.sort_values(by='일자', ascending=True).reset_index(drop=True)
    
    full_date_range = pd.to_datetime(pd.date_range(start=df['일자'].min(), end=df['일자'].max()))
    df = df.set_index('일자').reindex(full_date_range).reset_index().rename(columns={'index': '일자'})
    
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method='linear')
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    print(f"데이터 보간 완료. 현재 데이터 개수: {len(df)}")
    
    df['year'] = df['일자'].dt.year
    df['month'] = df['일자'].dt.month
    df['day'] = df['일자'].dt.day
    df['weekday'] = df['일자'].dt.weekday
    
    opening_price = df['시가']
    df = df.drop(columns=['일자', '시가'])
    df['시가'] = opening_price
    
    # ========================= [오류 수정된 부분] =========================
    # '대비' 컬럼을 안정적으로 변환하는 함수
    def transform_daebi(value):
        s_value = str(value).replace(',', '')
        
        # NaN, '0', 빈 문자열 등의 경우 0.0을 반환
        if pd.isna(value) or s_value in ['nan', '0', '']:
            return 0.0

        sign = 1.0
        numeric_part = s_value

        if s_value.startswith('▲'):
            sign = 1.0
            numeric_part = s_value[1:]
        elif s_value.startswith('▼'):
            sign = -1.0
            numeric_part = s_value[1:]
        
        # 숫자 부분만 남았을 때, 비어있다면 0.0을 반환 (예: '▲'만 있는 경우)
        if not numeric_part:
            return 0.0
            
        try:
            # 숫자 변환 시도
            return sign * float(numeric_part)
        except ValueError:
            # 만약 '보합' 같은 다른 문자열이 있어도 0.0을 반환
            return 0.0

    if '대비' in df.columns:
        df['대비'] = df['대비'].apply(transform_daebi)
    # ====================================================================

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = df[col].str.replace(',', '').astype(float)
            except (AttributeError, ValueError):
                print(f"  -> '{col}' 컬럼은 숫자 변환이 불가능하여 넘어갑니다.")
                df = df.drop(columns=[col])

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)
    scaled_df = pd.DataFrame(scaled_data, columns=df.columns)
    
    print(f"[{file_path.split('/')[-1]}] 데이터 전처리 및 스케일링 완료.")
    return scaled_df, scaler


# ==================================================================================
# 2. 시계열 데이터 생성 함수
# ==================================================================================
def create_timeseries_data(dataset, timesteps):
    data_list = []
    for i in range(len(dataset) - timesteps):
        subset = dataset[i : (i + timesteps + 1)]
        data_list.append(subset)
    
    data_array = np.array(data_list)
    x = data_array[:, :-1, :-1] 
    y = data_array[:, -1, -1]   
    x_predict = dataset[-timesteps:, :-1].reshape(1, timesteps, -1)
    return x, y, x_predict

# ==================================================================================
# 3. 모델 생성 함수 (함수형 API)
# ==================================================================================
def build_gru_model(input_shape):
    inputs = Input(shape=input_shape)
    x = GRU(32, activation='relu')(inputs)
    x = Dense(128)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(64)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(32)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.25)(x)
    outputs = Dense(1)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==================================================================================
# 4. 메인 실행 로직
# ==================================================================================
if __name__ == '__main__':
    # --- 변수 설정 ---
    HANWHA_PATH = '/home/jjh/Project/_data/hanwha/hanwhaaerospace250711.csv'
    SAMSUNG_PATH = '/home/jjh/Project/_data/hanwha/삼성전자250711.csv'
    SUBMIT_PATH = '/home/jjh/Project/_data/hanwha/'
    TIMESTEPS = 20
    
    # --- 데이터 준비 ---
    hanwha_df, hanwha_scaler = preprocess_data(HANWHA_PATH)
    samsung_df, samsung_scaler = preprocess_data(SAMSUNG_PATH, is_samsung=True)
    
    x_hanwha, y_hanwha, x_predict_hanwha = create_timeseries_data(hanwha_df.values, TIMESTEPS)
    x_samsung, y_samsung, x_predict_samsung = create_timeseries_data(samsung_df.values, TIMESTEPS)

    # --- 한화 모델 학습 ---
    print("\n--- 한화에어로스페이스 모델 학습 시작 ---")
    model_hanwha = build_gru_model(input_shape=(x_hanwha.shape[1], x_hanwha.shape[2]))
    model_hanwha.compile(loss='mse', optimizer='adam')
    es = EarlyStopping(monitor='loss', mode='min', patience=100, restore_best_weights=True)
    model_hanwha.fit(x_hanwha, y_hanwha, epochs=1000, batch_size=64, callbacks=[es], verbose=2)

    # --- 삼성전자 모델 학습 ---
    print("\n--- 삼성전자 모델 학습 시작 ---")
    model_samsung = build_gru_model(input_shape=(x_samsung.shape[1], x_samsung.shape[2]))
    model_samsung.compile(loss='mse', optimizer='adam')
    es = EarlyStopping(monitor='loss', mode='min', patience=100, restore_best_weights=True)
    model_samsung.fit(x_samsung, y_samsung, epochs=1000, batch_size=64, callbacks=[es], verbose=2)

    # --- 예측 (앙상블) ---
    print("\n--- 예측 및 앙상블 수행 ---")
    pred_hanwha_scaled = model_hanwha.predict(x_predict_hanwha)
    pred_samsung_scaled = model_samsung.predict(x_predict_samsung)

    def inverse_transform_prediction(scaled_pred, scaler, original_num_features):
        dummy_array = np.zeros((scaled_pred.shape[0], original_num_features))
        dummy_array[:, -1] = scaled_pred.flatten()
        original_scale_full = scaler.inverse_transform(dummy_array)
        return original_scale_full[:, -1]

    pred_hanwha_original = inverse_transform_prediction(pred_hanwha_scaled, hanwha_scaler, hanwha_df.shape[1])
    pred_samsung_original = inverse_transform_prediction(pred_samsung_scaled, samsung_scaler, samsung_df.shape[1])
    
    print(f"한화 모델 예측 시가 (복원): {pred_hanwha_original[0]:,.0f} 원")
    print(f"삼성 모델 예측 시가 (참고): {pred_samsung_original[0]:,.0f} 원")
    
    final_prediction = (pred_hanwha_original + pred_samsung_original) / 2
    print(f"앙상블 최종 예측 시가: {final_prediction[0]:,.0f} 원")

    # --- 제출 파일 생성 ---
    date_str = datetime.datetime.now().strftime("%m%d_%H%M%S")
    submission_csv = pd.read_csv(SUBMIT_PATH + 'sample_submit.csv')

    submission_csv['시가'] = np.round(final_prediction)
    
    myFilepath = "".join([SUBMIT_PATH, '정재호_앙상블_', date_str, '.csv'])
    submission_csv.to_csv(myFilepath, index=False)
    
