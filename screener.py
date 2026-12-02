import json
import os
import time
from datetime import datetime, timedelta
import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import requests

# 설정값
MIN_TRADING_VALUE = 10_000_000_000  # 최소 거래대금: 100억 원
MIN_PRICE = 2000                    # 최소 주가: 2,000원
OUTPUT_PATH = "data/signals.json"


def get_top_liquid_stocks() -> list:
    """네이버 금융 API에서 코스피/코스닥 시가총액 상위 종목(각 100개) 수집"""
    headers = {"User-Agent": "Mozilla/5.0"}
    candidates = []

    for market in ["KOSPI", "KOSDAQ"]:
        url = f"https://m.stock.naver.com/api/stocks/marketValue/{market}?page=1&pageSize=100"
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        stocks = res.json().get("stocks", [])

        for s in stocks:
            try:
                ticker = s["itemCode"]
                name = s["stockName"]
                close_price = int(str(s["closePrice"]).replace(",", ""))
                change_pct = float(str(s.get("fluctuationsRatio", 0)).replace(",", ""))
                # 네이버 API 거래대금은 백만원 단위인 경우가 많아 원 단위로 환산
                val_raw = str(s.get("accumulatedTradingValue", "0")).replace(",", "")
                trading_value = int(val_raw) * 1_000_000 if val_raw.isdigit() else 0

                if close_price >= MIN_PRICE and trading_value >= MIN_TRADING_VALUE:
                    candidates.append({
                        "ticker": ticker,
                        "name": name,
                        "change_pct": change_pct,
                        "trading_value_krw": trading_value,
                    })
            except Exception:
                continue

    # 거래대금 순으로 정렬
    candidates.sort(key=lambda x: x["trading_value_krw"], reverse=True)
    return candidates


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """기술적 지표 계산 (이평선, RSI, ATR, 거래량 비율)"""
    df = df.copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    for period in [5, 20, 50, 150, 200]:
        df[f"MA{period}"] = close.rolling(window=period).mean()

    df["VOL_MA20"] = volume.rolling(window=20).mean()
    df["VOL_RATIO"] = volume / df["VOL_MA20"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI14"] = 100 - (100 / (1 + rs))

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(window=14).mean()

    df["RANGE"] = high - low
    df["RANGE_MA10"] = df["RANGE"].rolling(window=10).mean()

    return df


def evaluate_strategies(df: pd.DataFrame) -> list:
    """3대 투자자 차트 전략 부합 여부 판별"""
    if len(df) < 200:
        return []

    latest = df.iloc[-1]
    prev_20_high = df["High"].iloc[-21:-1].max()
    high_52w = df["High"].iloc[-250:].max()
    low_52w = df["Low"].iloc[-250:].min()

    matched = []

    # 1. 마크 미너비니 (트렌드 템플릿 + 변동성 수축)
    if (
        latest["Close"] > latest["MA50"] > latest["MA150"] > latest["MA200"]
        and latest["Close"] >= low_52w * 1.30
        and latest["Close"] >= high_52w * 0.75
        and df["RANGE"].iloc[-5:].mean() < df["RANGE"].iloc[-20:].mean() * 0.85
    ):
        matched.append("Minervini_VCP")

    # 2. 윌리엄 오닐 (거래량 동반 20일 신고가 돌파)
    if (
        latest["Close"] > prev_20_high
        and latest["Close"] > latest["Open"]
        and latest["VOL_RATIO"] >= 1.5
        and latest["RSI14"] < 75
    ):
        matched.append("ONeil_Breakout")

    # 3. 래리 윌리엄스 (상승 추세 내 변동성 축소 -> 익일 변동성 돌파 대기)
    if (
        latest["Close"] > latest["MA20"]
        and latest["MA20"] > df["MA20"].iloc[-5]
        and latest["RANGE"] < latest["RANGE_MA10"] * 0.75
        and 45 <= latest["RSI14"] <= 68
    ):
        matched.append("Williams_Ready")

    return matched


def run_screener():
    start_date = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
    print("네이버 금융 기반 스크리닝 시작...")

    candidates = get_top_liquid_stocks()
    print(f"1차 유동성 필터 통과 종목 수: {len(candidates)}개")

    results = []
    latest_market_date = datetime.now().strftime("%Y%m%d")

    for item in candidates:
        ticker = item["ticker"]
        try:
            df = fdr.DataReader(ticker, start_date)
            if df is None or len(df) < 200:
                continue

            df = calculate_indicators(df)
            strategies = evaluate_strategies(df)

            if not strategies:
                continue

            latest = df.iloc[-1]
            latest_market_date = df.index[-1].strftime("%Y%m%d")
            atr = float(latest["ATR14"]) if pd.notna(latest["ATR14"]) else 0.0
            close_price = int(latest["Close"])
            day_range = int(latest["RANGE"])

            chart_data = []
            for dt, row in df.tail(60).iterrows():
                chart_data.append({
                    "time": dt.strftime("%Y-%m-%d"),
                    "open": int(row["Open"]),
                    "high": int(row["High"]),
                    "low": int(row["Low"]),
                    "close": int(row["Close"]),
                    "volume": int(row["Volume"])
                })

            results.append({
                "ticker": ticker,
                "name": item["name"],
                "close": close_price,
                "change_pct": round(item["change_pct"], 2),
                "trading_value_krw": item["trading_value_krw"],
                "strategies": strategies,
                "metrics": {
                    "rsi14": round(float(latest["RSI14"]), 1),
                    "vol_ratio": round(float(latest["VOL_RATIO"]), 2),
                    "atr14": round(atr, 0),
                    "ma20": round(float(latest["MA20"]), 0),
                    "ma50": round(float(latest["MA50"]), 0),
                    "williams_k_offset": int(day_range * 0.5)
                },
                "levels": {
                    "stop_loss": int(close_price - atr * 1.5),
                    "target_1": int(close_price + atr * 2.5)
                },
                "chart": chart_data
            })
            time.sleep(0.05)

        except Exception as e:
            print(f"Error processing {ticker}: {e}")
            continue

    results.sort(key=lambda x: x["trading_value_krw"], reverse=True)
    output_payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market_date": latest_market_date,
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
