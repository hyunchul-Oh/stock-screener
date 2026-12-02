import json
import os
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pykrx import stock

# 설정값
MIN_TRADING_VALUE = 10_000_000_000  # 최소 거래대금: 100억 원
MIN_PRICE = 2000                    # 최소 주가: 2,000원 (동전주 제외)
OUTPUT_PATH = "data/signals.json"


def get_latest_trading_date() -> str:
    """가장 최근 영업일(YYYYMMDD)을 반환"""
    return stock.get_nearest_business_day_in_a_week()


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """기술적 지표 계산 (이평선, RSI, ATR, 거래량 비율)"""
    df = df.copy()
    close = df["종가"]
    high = df["고가"]
    low = df["저가"]
    volume = df["거래량"]

    # 이동평균선
    for period in [5, 20, 50, 150, 200]:
        df[f"MA{period}"] = close.rolling(window=period).mean()

    # 20일 평균 거래량 및 거래량 급증 배수
    df["VOL_MA20"] = volume.rolling(window=20).mean()
    df["VOL_RATIO"] = volume / df["VOL_MA20"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    # ATR (14) - 손절가/목표가 산출 기준
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(window=14).mean()

    # 일일 변동폭 (래리 윌리엄스용)
    df["RANGE"] = high - low
    df["RANGE_MA10"] = df["RANGE"].rolling(window=10).mean()

    return df


def evaluate_strategies(df: pd.DataFrame) -> list:
    """3대 투자자 차트 전략 부합 여부 판별"""
    if len(df) < 200:
        return []

    latest = df.iloc[-1]
    prev_20_high = df["고가"].iloc[-21:-1].max()
    high_52w = df["고가"].iloc[-250:].max()
    low_52w = df["저가"].iloc[-250:].min()

    matched = []

    # 1. 마크 미너비니 (트렌드 템플릿 + 변동성 수축)
    if (
        latest["종가"] > latest["MA50"] > latest["MA150"] > latest["MA200"]
        and latest["종가"] >= low_52w * 1.30
        and latest["종가"] >= high_52w * 0.75
        and df["RANGE"].iloc[-5:].mean() < df["RANGE"].iloc[-20:].mean() * 0.85
    ):
        matched.append("Minervini_VCP")

    # 2. 윌리엄 오닐 (거래량 동반 20일 신고가 돌파)
    if (
        latest["종가"] > prev_20_high
        and latest["종가"] > latest["시가"]
        and latest["VOL_RATIO"] >= 1.5
        and latest["RSI14"] < 75  # 과열 극단치 제외
    ):
        matched.append("ONeil_Breakout")

    # 3. 래리 윌리엄스 (상승 추세 내 변동성 축소 -> 익일 변동성 돌파 대기)
    if (
        latest["종가"] > latest["MA20"]
        and latest["MA20"] > df["MA20"].iloc[-5]
        and latest["RANGE"] < latest["RANGE_MA10"] * 0.75
        and 45 <= latest["RSI14"] <= 68
    ):
        matched.append("Williams_Ready")

    return matched


def run_screener():
    target_date = get_latest_trading_date()
    start_date = (datetime.strptime(target_date, "%Y%m%d") - timedelta(days=400)).strftime("%Y%m%d")
    print(f"[{target_date}] 스크리닝 시작...")

    # 1차 필터: 당일 전 종목 거래대금 & 주가 필터링 (단 1회 호출)
    daily_all = stock.get_market_ohlcv(target_date, market="ALL")
    candidates = daily_all[
        (daily_all["거래대금"] >= MIN_TRADING_VALUE) &
        (daily_all["종가"] >= MIN_PRICE)
    ].sort_values(by="거래대금", ascending=False)

    print(f"1차 유동성 필터 통과 종목 수: {len(candidates)}개")

    results = []
    for ticker in candidates.index:
        try:
            df = stock.get_market_ohlcv(start_date, target_date, ticker)
            if len(df) < 200:
                continue

            df = calculate_indicators(df)
            strategies = evaluate_strategies(df)

            if not strategies:
                continue

            latest = df.iloc[-1]
            name = stock.get_market_ticker_name(ticker)
            atr = float(latest["ATR14"]) if pd.notna(latest["ATR14"]) else 0.0
            close_price = int(latest["종가"])
            day_range = int(latest["RANGE"])

            # 웹앱 차트 렌더링용 최근 60일 캔들 데이터
            chart_data = []
            for dt, row in df.tail(60).iterrows():
                chart_data.append({
                    "time": dt.strftime("%Y-%m-%d"),
                    "open": int(row["시가"]),
                    "high": int(row["고가"]),
                    "low": int(row["저가"]),
                    "close": int(row["종가"]),
                    "volume": int(row["거래량"])
                })

            results.append({
                "ticker": ticker,
                "name": name,
                "close": close_price,
                "change_pct": round(float(candidates.loc[ticker, "등락률"]), 2),
                "trading_value_krw": int(candidates.loc[ticker, "거래대금"]),
                "strategies": strategies,
                "metrics": {
                    "rsi14": round(float(latest["RSI14"]), 1),
                    "vol_ratio": round(float(latest["VOL_RATIO"]), 2),
                    "atr14": round(atr, 0),
                    "ma20": round(float(latest["MA20"]), 0),
                    "ma50": round(float(latest["MA50"]), 0),
                    "williams_k_offset": int(day_range * 0.5)  # 익일 시가 + 이 값 = 돌파가
                },
                "levels": {
                    "stop_loss": int(close_price - atr * 1.5),
                    "target_1": int(close_price + atr * 2.5)
                },
                "chart": chart_data
            })
            time.sleep(0.05)  # 서버 부하 방지

        except Exception as e:
            print(f"Error processing {ticker}: {e}")
            continue

    # 거래대금 순으로 정렬 후 상위 25개만 저장
    results.sort(key=lambda x: x["trading_value_krw"], reverse=True)
    output_payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market_date": target_date,
        "total_scanned": len(candidates),
        "matched_count": len(results),
        "stocks": results[:25]
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"완료: {len(results)}개 종목 추출 -> {OUTPUT_PATH} 저장")


if __name__ == "__main__":
    run_screener()
