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
# 1. 데이터 전처리 함수 (이전과 동일)
# ==================================================================================
def preprocess_data(file_path):
    print(f"\n[{file_path.split('/')[-1]}] 데이터 전처리를 시작합니다.")
    df = pd.read_csv(file_path, encoding='cp949')
    df['일자'] = pd.to_datetime(df['일자'])
    df = df.sort_values(by='일자', ascending=True).reset_index(drop=True)
    
    # '일자'를 인덱스로 설정 (날짜 병합을 위해)
    df = df.set_index('일자')
    
    # '대비' 컬럼 변환 로직 (이전 코드의 안정적인 로직 사용)
    def transform_daebi(value):
        s_value = str(value).replace(',', '')
        if pd.isna(value) or s_value in ['nan', '0', '']: return 0.0
        sign = 1.0
        numeric_part = s_value
        if s_value.startswith('▲'): numeric_part = s_value[1:]
        elif s_value.startswith('▼'): sign = -1.0; numeric_part = s_value[1:]
        if not numeric_part: return 0.0
        try: return sign * float(numeric_part)
        except ValueError: return 0.0

    if '대비' in df.columns:
        df['대비'] = df['대비'].apply(transform_daebi)

    # 모든 object 컬럼을 숫자로 변환
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = df[col].str.replace(',', '').astype(float)
            except (AttributeError, ValueError):
                print(f"  -> '{col}' 컬럼은 숫자 변환 불가, 제거합니다.")
                df = df.drop(columns=[col])

    # 결측치 보간 (ffill, bfill은 나중에 병합 후 처리)
    df = df.interpolate(method='linear')
    print(f"[{file_path.split('/')[-1]}] 1차 전처리 완료.")
    return df

# ==================================================================================
# 2. 시계열 데이터 생성 함수 (수정됨)
# ==================================================================================
def create_timeseries_data(dataset, timesteps, y_target_index):
    data_list = []
    # Y값이 존재하지 않는 마지막 timesteps는 제외해야 하므로 len(dataset) - timesteps
    for i in range(len(dataset) - timesteps):
        # x는 i부터 timesteps 개수만큼, y는 그 다음날 데이터
        subset_x = dataset[i : (i + timesteps)]
        subset_y = dataset[i + timesteps, y_target_index]
        data_list.append([subset_x, subset_y])

    data_array = np.array([item[0] for item in data_list])
    y_array = np.array([item[1] for item in data_list])
    
    x = data_array
    y = y_array
    
    # 예측에 사용할 마지막 데이터셋
    x_predict = dataset[-timesteps:].reshape(1, timesteps, -1)

    return x, y, x_predict

# ==================================================================================
# 3. 모델 생성 함수 (이전과 동일)
# ==================================================================================
def build_gru_model(input_shape):
    inputs = Input(shape=input_shape)
    x = GRU(64, activation='relu', return_sequences=True)(inputs) # return_sequences 추가
    x = GRU(32, activation='relu')(x)
    x = Dense(128)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.5)(x)
    x = Dense(64)(x); x = BatchNormalization()(x); x = Activation('relu')(x); x = Dropout(0.3)(x)
    outputs = Dense(1)(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

# ==================================================================================
# 4. 메인 실행 로직 (피처 앙상블 방식으로 수정)
# ==================================================================================
if __name__ == '__main__':
    # --- 변수 설정 ---
    HANWHA_PATH = '/home/jjh/Project/_data/hanwha/hanwhaaerospace250711.csv'
    SAMSUNG_PATH = '/home/jjh/Project/_data/hanwha/삼성전자250711.csv'
    SUBMIT_PATH = '/home/jjh/Project/_data/hanwha/'
    TIMESTEPS = 20
    
    # --- 1. 각 데이터 1차 전처리 ---
    hanwha_df = preprocess_data(HANWHA_PATH)
    samsung_df = preprocess_data(SAMSUNG_PATH)

    # --- 2. 데이터 병합 (피처 앙상블의 핵심) ---
    print("\n--- 데이터프레임 병합 (피처 앙상블) ---")
    # 각 컬럼명에 회사명을 붙여 구분 (예: 시가_한화, 시가_삼성)
    hanwha_df.columns = [f"{col}_한화" for col in hanwha_df.columns]
    samsung_df.columns = [f"{col}_삼성" for col in samsung_df.columns]
    
    # '일자' 인덱스를 기준으로 두 데이터프레임을 합침 (outer join으로 모든 날짜 보존)
    merged_df = pd.merge(hanwha_df, samsung_df, left_index=True, right_index=True, how='outer')
    
    # 합친 후 발생할 수 있는 결측치를 다시 한번 보간
    merged_df.interpolate(method='linear', inplace=True)
    merged_df.fillna(method='ffill', inplace=True) # 맨 앞이 비었을 경우
    merged_df.fillna(method='bfill', inplace=True) # 맨 뒤가 비었을 경우
    
    print(f"병합 후 전체 데이터 shape: {merged_df.shape}")
    print("병합된 데이터 샘플:\n", merged_df.head())

    # --- 3. 스케일링 및 데이터 준비 ---
    # 중요: 예측 대상인 '시가_한화'를 맨 뒤로 옮겨야 y값 분리가 쉬움
    target_col = '시가_한화'
    other_cols = [col for col in merged_df.columns if col != target_col]
    final_df = merged_df[other_cols + [target_col]]

    # 스케일러 적용
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(final_df)
    
    # y값의 인덱스 저장 (나중에 역변환에 사용)
    y_target_index = final_df.columns.get_loc(target_col)
    
    # 시계열 데이터 생성
    x, y, x_predict = create_timeseries_data(scaled_data, TIMESTEPS, y_target_index)
    print(f"\n생성된 데이터 shape: x={x.shape}, y={y.shape}, x_predict={x_predict.shape}")

    # --- 4. 단일 모델 학습 ---
    print("\n--- 앙상블된 피처로 모델 학습 시작 ---")
    model = build_gru_model(input_shape=(x.shape[1], x.shape[2]))
    model.compile(loss='mse', optimizer='adam')
    es = EarlyStopping(monitor='loss', mode='min', patience=50, restore_best_weights=True)
    model.fit(x, y, epochs=500, batch_size=64, callbacks=[es], verbose=2)

    # --- 5. 예측 및 결과 저장 ---
    print("\n--- 최종 예측 수행 ---")
    scaled_prediction = model.predict(x_predict)

    # 스케일링된 예측값을 원래 값으로 역변환 (중요!)
    # 더미 배열을 만들어 예측값을 y 위치에 넣고 inverse_transform 수행
    dummy_array = np.zeros((scaled_prediction.shape[0], scaled_data.shape[1]))
    dummy_array[:, y_target_index] = scaled_prediction.flatten()
    final_prediction = scaler.inverse_transform(dummy_array)[:, y_target_index]
    
    print(f"최종 예측된 한화에어로스페이스 시가: {final_prediction[0]:,.0f} 원")

    # 제출 파일 생성
    date_str = datetime.datetime.now().strftime("%m%d_%H%M")
    try:
        submission_csv = pd.read_csv(SUBMIT_PATH + 'sample_submit.csv')
    except FileNotFoundError:
        submission_csv = pd.DataFrame({'일자': [pd.to_datetime('today').strftime('%Y-%m-%d')], '시가': [0]})

    submission_csv['시가'] = np.round(final_prediction)
    myFilepath = "".join([SUBMIT_PATH, '정재호_피처앙상블_', date_str, '.csv'])
    submission_csv.to_csv(myFilepath, index=False)
    
    print(f"\n최종 제출 파일이 '{myFilepath}' 경로에 저장되었습니다.")
