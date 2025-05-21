import numpy as np
import matplotlib.pylab as plt

# 처리할 2차원 데이터 (13x2 형태의 배열)
# .T (Transpose)를 사용하여 열 기준으로 데이터를 구성합니다.
aaa = np.array([[-10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 50],
                [100, 200, -30, 400, 500, 600, -70000, 800, 900, 1000, 210, 420, 350]]).T

def find_outliers_by_column(data):
    """
    2D 배열의 각 열에 대해 이상치를 탐지하는 함수
    """
    outlier_indices_list = [] # 각 열의 이상치 위치를 저장할 리스트

    # 데이터의 열(column) 개수만큼 반복
    for i in range(data.shape[1]):
        # 현재 열의 데이터 선택
        column_data = data[:, i]

        print(f"========== [ Column {i} ] ==========")
        
        # 1. 사분위수 계산
        quartile_1, q2, quartile_3 = np.percentile(column_data, [25, 50, 75])
        print(f'1사분위: {quartile_1}')
        print(f'중앙값(q2): {q2}')
        print(f'3사분위: {quartile_3}')
        
        # 2. IQR 계산
        iqr = quartile_3 - quartile_1
        print(f'IQR: {iqr}')
        
        # 3. 이상치 경계 계산
        lower_bound = quartile_1 - (iqr * 1.5)
        upper_bound = quartile_3 + (iqr * 1.5)
        print(f'하단 경계: {lower_bound}')
        print(f'상단 경계: {upper_bound}')
        
        # 4. 이상치 위치 탐지
        outlier_loc = np.where((column_data > upper_bound) | (column_data < lower_bound))
        outlier_indices_list.append(outlier_loc)
        
        print(f'이상치의 위치: {outlier_loc[0]}') # .where()는 튜플을 반환하므로 [0]으로 인덱스 배열에 접근
        print(f"이상치 값: {column_data[outlier_loc]}")
        print("=" * 30 + "\n")
        
    return outlier_indices_list

# 함수 실행하여 이상치 탐지
outlier_loc_list = find_outliers_by_column(aaa)

# Boxplot 시각화
plt.figure(figsize=(10, 6)) # 그래프 크기 조절
plt.boxplot(aaa)
plt.title('Boxplot for Each Column')
plt.xticks([1, 2], ['Column 0 Data', 'Column 1 Data']) # 각 박스플롯의 라벨 설정
plt.ylabel('Value')
plt.grid(True, linestyle='--', alpha=0.6) # 가독성을 위한 그리드 추가
plt.show()
