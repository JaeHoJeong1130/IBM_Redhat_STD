import pandas as pd
from pykrx import stock
import time

# 1. 데이터 조회 기간 및 종목코드 설정
start_date = "20080310"
end_date = "20250711"
ticker = "272210"  # 한화시스템 종목코드
stock_name = "한화시스템"

try:
    # 2. 주가 정보 (시가, 고가, 저가, 종가, 거래량, 거래대금) 조회
    print(f"[{stock_name}({ticker})] OHLCV 데이터를 조회합니다... (기간: {start_date}~{end_date})")
    ohlcv_df = stock.get_market_ohlcv_by_date(fromdate=start_date, todate=end_date, ticker=ticker)
    
    if ohlcv_df.empty:
        raise ValueError(f"해당 기간에 데이터가 없습니다. (참고: {stock_name} 상장일은 2019-11-13 입니다.)")

    # '거래대금' 컬럼이 없는 경우, '종가' * '거래량'으로 근사값 계산
    if '거래대금' not in ohlcv_df.columns:
        print("주의: '거래대금' 컬럼이 없어, '종가' * '거래량'으로 근사값을 계산합니다.")
        if '종가' in ohlcv_df.columns and '거래량' in ohlcv_df.columns:
            ohlcv_df['거래대금'] = ohlcv_df['종가'] * ohlcv_df['거래량']
        else:
            raise ValueError("종가 또는 거래량 데이터가 없어 거래대금을 계산할 수 없습니다.")

    time.sleep(1)

    # 3. 투자자별 거래 정보 조회
    print(f"[{stock_name}({ticker})] 투자자별 거래량 데이터를 조회합니다...")
    investor_df = stock.get_market_trading_volume_by_date(fromdate=start_date, todate=end_date, ticker=ticker)

    # 컬럼 이름 표준화 ('기관합계', '외국인합계' 처리)
    columns_to_rename = {}
    if '개인' in investor_df.columns: columns_to_rename['개인'] = '개인'
    if '기관' in investor_df.columns: columns_to_rename['기관'] = '기관'
    elif '기관합계' in investor_df.columns: columns_to_rename['기관합계'] = '기관'
    if '외국인' in investor_df.columns: columns_to_rename['외국인'] = '외인(수량)'
    elif '외국인합계' in investor_df.columns: columns_to_rename['외국인합계'] = '외인(수량)'

    if not investor_df.empty and columns_to_rename:
        investor_df = investor_df[list(columns_to_rename.keys())].rename(columns=columns_to_rename)
    else:
        investor_df = pd.DataFrame(index=ohlcv_df.index)

    # 4. 데이터프레임 병합
    print("조회된 데이터를 병합합니다...")
    df = pd.merge(ohlcv_df, investor_df, left_index=True, right_index=True, how='left')

    # 5. 파생 변수 계산 및 컬럼 정리
    print("필요한 컬럼을 계산하고 정리합니다...")
    df['대비'] = df['종가'].diff()
    df['거래대금(백만)'] = (df['거래대금'] / 1000000).round(2)
    
    final_columns = [
        '시가', '고가', '저가', '종가', '대비', '등락률', 
        '거래량', '거래대금(백만)', '개인', '기관', '외인(수량)'
    ]
    
    existing_columns = [col for col in final_columns if col in df.columns]
    df = df[existing_columns]

    df.reset_index(inplace=True)
    df.rename(columns={'날짜': '일자'}, inplace=True)
    df['일자'] = df['일자'].dt.strftime('%Y-%m-%d')

    # 날짜 내림차순 정렬
    print("데이터를 날짜 내림차순으로 정렬합니다...")
    df.sort_values(by='일자', ascending=False, inplace=True)
    
    # 6. CSV 파일로 저장
    file_name = f'hanwha_systems_stock_data_{start_date}_{end_date}.csv'
    print(f"데이터를 CSV 파일로 저장합니다: {file_name}")
    df.to_csv(file_name, index=False, encoding='utf-8-sig')

    print(f"\n✅ {stock_name} 데이터 작업이 성공적으로 완료되었습니다!")

except Exception as e:
    print(f"❌ 오류가 발생했습니다: {e}")
