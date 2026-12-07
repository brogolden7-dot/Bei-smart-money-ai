import io
import time
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="GOLDEN SMART MONEY AI | Scalping", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 10px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

st.title("📈 GOLDEN SMART MONEY AI")
st.caption("Scalping BEI • Filter presisi • Proxy akumulasi OHLCV • VWAP • EMA • MACD • RSI • Risk-based lot sizing")
st.warning(
    "Alat bantu analisis, bukan robot auto-trading. Data Yahoo Finance dapat terlambat/tidak lengkap. "
    "Sinyal hanya kandidat; periksa order book, spread, antrean, dan kondisi pasar sebelum transaksi."
)

DEFAULT_CAPITAL = 10_000_000
DEFAULT_RISK = 1.0
MIN_DAILY_TURNOVER = 5_000_000_000
BUY_DAILY_TURNOVER = 10_000_000_000
JAKARTA = ZoneInfo("Asia/Jakarta")
# Freshness otomatis: 10 menit untuk 5m, 20 menit untuk 15m.

def idx_tick(price):
    if price < 200: return 1
    if price < 500: return 2
    if price < 2000: return 5
    if price < 5000: return 10
    return 25

def round_tick(price, direction="nearest"):
    if not np.isfinite(price) or price <= 0:
        return price
    tick = idx_tick(price)
    units = price / tick
    if direction == "down":
        return float(np.floor(units) * tick)
    if direction == "up":
        return float(np.ceil(units) * tick)
    return float(round(units) * tick)

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)

def atr(df, period=14):
    prev = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev).abs(),
        (df["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def safe_float(x, default=np.nan):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def market_status_now(now=None):
    """Jam sesi reguler BEI versi sederhana; tidak memuat kalender hari libur bursa."""
    now = now or datetime.now(JAKARTA)
    if now.weekday() >= 5:
        return False, "Akhir pekan"
    t = now.time()
    if now.weekday() == 4:  # Jumat
        opened = dtime(9, 0) <= t < dtime(11, 30) or dtime(14, 0) <= t < dtime(15, 50)
    else:
        opened = dtime(9, 0) <= t < dtime(12, 0) or dtime(13, 30) <= t < dtime(15, 50)
    return opened, ("Sesi perdagangan" if opened else "Di luar jam sesi reguler")

def jakarta_timestamp(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(JAKARTA)
    return ts.tz_convert(JAKARTA)

def completed_intraday_frame(frame, interval, now=None):
    """Buang candle terakhir bila interval candle tersebut belum selesai."""
    x = frame.copy().dropna().sort_index()
    if x.empty:
        return x, None, None
    now = now or datetime.now(JAKARTA)
    minutes = 5 if interval == "5m" else 15
    last_ts = jakarta_timestamp(x.index[-1])
    # Timestamp Yahoo umumnya adalah waktu mulai candle.
    if last_ts.to_pydatetime() + timedelta(minutes=minutes) > now:
        x = x.iloc[:-1]
    if x.empty:
        return x, last_ts, None
    used_ts = jakarta_timestamp(x.index[-1])
    # Ukur umur sejak candle selesai, bukan sejak candle mulai.
    candle_close_ts = used_ts.to_pydatetime() + timedelta(minutes=minutes)
    age_minutes = max(0.0, (now - candle_close_ts).total_seconds() / 60.0)
    return x, used_ts, age_minutes

def normalize_validation_file(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    # Format file validasi yang diunggah pengguna
    if "ticker yahoo" in frame.columns:
        frame["ticker"] = frame["ticker yahoo"].astype(str).str.strip().str.upper()
    if "status data" in frame.columns:
        frame = frame[frame["status data"].astype(str).str.upper().eq("TERSEDIA")]
    if "kode" not in frame.columns and "kode " in frame.columns:
        frame["kode"] = frame["kode "]
    if "ticker" not in frame.columns:
        raise ValueError("CSV harus memiliki kolom ticker atau Ticker Yahoo.")
    frame["ticker"] = frame["ticker"].astype(str).str.strip().str.upper()
    frame = frame[frame["ticker"].str.endswith(".JK")]
    if "kode" not in frame.columns:
        frame["kode"] = frame["ticker"].str.replace(".JK", "", regex=False)
    if "last_data" not in frame.columns:
        frame["last_data"] = frame.get("tanggal terakhir", "")
    frame = frame.drop_duplicates("ticker")
    return frame[["ticker", "kode", "last_data"]].reset_index(drop=True)

def extract_symbol_frame(data, ticker):
    """Normalisasi hasil yfinance untuk kolom flat maupun MultiIndex."""
    if data is None or getattr(data, "empty", True):
        return pd.DataFrame()
    out = None
    if isinstance(data.columns, pd.MultiIndex):
        for level in range(data.columns.nlevels):
            try:
                if ticker in data.columns.get_level_values(level):
                    out = data.xs(ticker, axis=1, level=level, drop_level=True)
                    break
            except Exception:
                pass
        if out is None:
            # Fallback: cocokkan simbol pada representasi label kolom.
            matches = [c for c in data.columns if ticker in tuple(map(str, c))]
            if matches:
                out = data.loc[:, matches].copy()
                out.columns = [str(c[0] if str(c[0]) not in ("Open","High","Low","Close","Volume") else c[-1]) for c in matches]
    else:
        out = data.copy()
    if out is None or getattr(out, "empty", True):
        return pd.DataFrame()
    # Hilangkan level kolom yang tersisa dan samakan kapitalisasi nama.
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [next((str(v) for v in col if str(v) in ("Open","High","Low","Close","Volume")), str(col[-1])) for col in out.columns]
    out.columns = [str(c).strip().title() for c in out.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in out.columns for c in required):
        return pd.DataFrame()
    out = out[required].copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["Close"]).sort_index()


@st.cache_data(ttl=240, show_spinner=False)
def download_daily(tickers):
    """Batch kecil + fallback per ticker; kembalikan data dan log diagnostik."""
    result, diagnostics = {}, []
    for start in range(0, len(tickers), 10):
        batch = list(tickers[start:start+10])
        batch_data = None
        batch_error = ""
        try:
            batch_data = yf.download(
                tickers=batch, period="3mo", interval="1d",
                auto_adjust=True, group_by="ticker", progress=False,
                threads=False, timeout=20
            )
        except Exception as exc:
            batch_error = f"Batch error: {type(exc).__name__}: {exc}"
        missing = []
        for ticker in batch:
            frame = extract_symbol_frame(batch_data, ticker)
            if len(frame) >= 30:
                result[ticker] = frame
                diagnostics.append({"Tahap":"Harian","Ticker":ticker,"Status":"OK","Baris":len(frame),"Detail":"Batch download"})
            else:
                missing.append(ticker)
        # Fallback individual untuk simbol yang hilang/gagal pada batch.
        for ticker in missing:
            try:
                hist = yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=True, timeout=20)
                frame = extract_symbol_frame(hist, ticker)
                if len(frame) >= 30:
                    result[ticker] = frame
                    diagnostics.append({"Tahap":"Harian","Ticker":ticker,"Status":"OK-RETRY","Baris":len(frame),"Detail":"Fallback per ticker"})
                else:
                    diagnostics.append({"Tahap":"Harian","Ticker":ticker,"Status":"DATA KURANG/KOSONG","Baris":len(frame),"Detail":batch_error or "Riwayat harian kurang dari 30 baris"})
            except Exception as exc:
                diagnostics.append({"Tahap":"Harian","Ticker":ticker,"Status":"GAGAL","Baris":0,"Detail":f"{type(exc).__name__}: {exc}"[:240]})
    return result, diagnostics


@st.cache_data(ttl=75, show_spinner=False)
def download_intraday(tickers, interval):
    """Unduh intraday dalam batch kecil, lalu retry ticker yang gagal secara individual."""
    result, diagnostics = {}, []
    for start in range(0, len(tickers), 5):
        batch = list(tickers[start:start+5])
        batch_data, batch_error = None, ""
        try:
            batch_data = yf.download(
                tickers=batch, period="5d", interval=interval,
                auto_adjust=True, group_by="ticker", progress=False,
                threads=False, timeout=20, prepost=False
            )
        except Exception as exc:
            batch_error = f"Batch error: {type(exc).__name__}: {exc}"
        missing = []
        for ticker in batch:
            frame = extract_symbol_frame(batch_data, ticker)
            if len(frame) >= 25:
                result[ticker] = frame
                diagnostics.append({"Tahap":"Intraday","Ticker":ticker,"Status":"OK","Baris":len(frame),"Detail":"Batch download"})
            else:
                missing.append(ticker)
        for ticker in missing:
            try:
                hist = yf.Ticker(ticker).history(period="5d", interval=interval, auto_adjust=True, prepost=False, timeout=20)
                frame = extract_symbol_frame(hist, ticker)
                if len(frame) >= 25:
                    result[ticker] = frame
                    diagnostics.append({"Tahap":"Intraday","Ticker":ticker,"Status":"OK-RETRY","Baris":len(frame),"Detail":"Fallback per ticker"})
                else:
                    diagnostics.append({"Tahap":"Intraday","Ticker":ticker,"Status":"DATA KURANG/KOSONG","Baris":len(frame),"Detail":batch_error or f"Intraday kurang dari 25 candle; cek dukungan interval {interval}"})
            except Exception as exc:
                diagnostics.append({"Tahap":"Intraday","Ticker":ticker,"Status":"GAGAL","Baris":0,"Detail":f"{type(exc).__name__}: {exc}"[:240]})
    return result, diagnostics

def daily_quality(frame):
    close, vol = frame["Close"], frame["Volume"]
    turnover = close * vol
    avg_turnover = safe_float(turnover.tail(20).mean(), 0)
    avg_volume = safe_float(vol.tail(20).mean(), 0)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ma50 = close.rolling(50).mean()
    last = safe_float(close.iloc[-1])
    trend = bool(last > ema20.iloc[-1] and ema20.iloc[-1] > ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else bool(last > ema20.iloc[-1])
    return {
        "last_daily": last,
        "avg_turnover": avg_turnover,
        "avg_volume": avg_volume,
        "daily_trend": trend,
        "daily_change": safe_float((close.iloc[-1] / close.iloc[-2] - 1) * 100) if len(close) > 1 else 0,
        "daily_date": str(frame.index[-1])[:10]
    }

def analyze_intraday(ticker, frame, daily_info, capital, risk_pct,
                     interval="5m", market_open=False,
                     min_turnover=MIN_DAILY_TURNOVER, buy_turnover=BUY_DAILY_TURNOVER,
                     owned_tickers=None):
    now = datetime.now(JAKARTA)
    x, last_candle_ts, age_minutes = completed_intraday_frame(frame, interval, now)
    if len(x) < 25 or last_candle_ts is None:
        return None

    close, high, low, volume = x["Close"], x["High"], x["Low"], x["Volume"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    rsi_now = safe_float(rsi(close).iloc[-1], 50)
    typical = (high + low + close) / 3
    dates = pd.Index(x.index.date)
    pv = typical * volume
    vwap_series = pv.groupby(dates).cumsum() / volume.groupby(dates).cumsum().replace(0, np.nan)
    vwap_now = safe_float(vwap_series.iloc[-1])
    price = safe_float(close.iloc[-1])
    # Validasi volume: pisahkan nilai nol, hilang, negatif, dan baseline tidak memadai.
    vol_last_raw = safe_float(volume.iloc[-1])
    vol_avg_raw = safe_float(volume.iloc[-21:-1].mean())
    vol_last_3_raw = safe_float(volume.tail(3).mean())
    # Validasi memakai aktivitas 3 candle selesai; candle terakhir tunggal
    # dapat bernilai nol pada feed Yahoo meski dua candle sebelumnya aktif.
    recent3_sum = safe_float(volume.tail(3).clip(lower=0).sum(), 0.0)
    if (not np.isfinite(vol_last_raw) or not np.isfinite(vol_avg_raw)
            or not np.isfinite(vol_last_3_raw) or (volume < 0).any()):
        volume_status = "DATA VOLUME INVALID"
    elif vol_avg_raw <= 0:
        volume_status = "BASELINE VOLUME INVALID"
    elif recent3_sum <= 0:
        volume_status = "VOLUME ZERO (3 CANDLE)"
    elif vol_last_raw == 0:
        volume_status = "VOLUME VALID (3 CANDLE; CANDLE TERAKHIR 0)"
    else:
        volume_status = "VOLUME VALID"
    vol_avg = vol_avg_raw if np.isfinite(vol_avg_raw) and vol_avg_raw > 0 else 0.0
    vol_last_ratio = (vol_last_raw / vol_avg) if vol_avg > 0 and np.isfinite(vol_last_raw) else np.nan
    vol_last3_ratio = (vol_last_3_raw / vol_avg) if vol_avg > 0 and np.isfinite(vol_last_3_raw) else np.nan
    # Gunakan rata-rata 3 candle terakhir untuk mengurangi noise satu candle.
    vol_ratio = vol_last3_ratio
    atr_now = safe_float(atr(x, 14).iloc[-1], price * 0.005)
    support = safe_float(low.tail(8).min(), price * 0.98)
    ema9_now, ema20_now = safe_float(ema9.iloc[-1]), safe_float(ema20.iloc[-1])
    macd_bull = bool(macd.iloc[-1] > macd_sig.iloc[-1])
    macd_rising = bool(macd.iloc[-1] > macd.iloc[-2])
    above_vwap = bool(price > vwap_now) if np.isfinite(vwap_now) else False
    intraday_up = price > ema9_now > ema20_now
    recent_high = safe_float(high.iloc[-7:-1].max(), price)
    breakout = price > recent_high

    avg_turnover = daily_info["avg_turnover"]
    # Filter dasar likuiditas 20D menjaga shortlist tetap dapat diperdagangkan.
    baseline_liquidity_ok = avg_turnover >= 1_000_000_000

    # Estimasi nilai transaksi hari ini dari candle intraday (typical price x volume).
    # Ini adalah proxy OHLCV, bukan turnover resmi bursa/tape transaksi.
    today_mask = [jakarta_timestamp(ts).date() == now.date() for ts in x.index]
    today_x = x.loc[today_mask].copy()
    if not today_x.empty:
        today_typical = (today_x["High"] + today_x["Low"] + today_x["Close"]) / 3
        today_turnover = safe_float((today_typical * today_x["Volume"]).sum(), 0.0)
        candle_range = (today_x["High"] - today_x["Low"]).replace(0, np.nan)
        clv = ((2 * today_x["Close"] - today_x["High"] - today_x["Low"]) / candle_range).clip(-1, 1)
        valid_flow = clv.notna() & today_x["Volume"].notna() & (today_x["Volume"] > 0)
        if valid_flow.any():
            accumulation_pressure = safe_float(
                np.average(clv[valid_flow], weights=today_x.loc[valid_flow, "Volume"]), 0.0
            )
        else:
            accumulation_pressure = 0.0
        up_volume = safe_float(today_x.loc[today_x["Close"] >= today_x["Open"], "Volume"].sum(), 0.0)
        total_today_volume = safe_float(today_x["Volume"].sum(), 0.0)
        up_volume_ratio = up_volume / total_today_volume if total_today_volume > 0 else 0.0
        # OBV slope beberapa candle terakhir sebagai konfirmasi tambahan, bukan bukti broker flow.
        signed_volume = np.where(today_x["Close"] >= today_x["Open"], today_x["Volume"], -today_x["Volume"])
        obv_proxy = pd.Series(signed_volume, index=today_x.index).cumsum()
        obv_rising = bool(len(obv_proxy) >= 4 and obv_proxy.iloc[-1] > obv_proxy.iloc[-4])
    else:
        today_turnover, accumulation_pressure, up_volume_ratio, obv_rising = 0.0, 0.0, 0.0, False

    today_turnover_ok = today_turnover >= min_turnover
    buy_turnover_ok = today_turnover >= buy_turnover
    if today_turnover < min_turnover:
        turnover_tier = "DI BAWAH Rp5 MILIAR"
    elif today_turnover < buy_turnover:
        turnover_tier = "WATCH Rp5–10 MILIAR"
    else:
        turnover_tier = "PRIORITAS ≥Rp10 MILIAR"
    # Proxy akumulasi OHLCV dibuat lebih selektif. Ini bukan identifikasi broker/institusi.
    # Akumulasi kuat: CLV berbobot volume positif, mayoritas volume pada candle naik,
    # dan OBV proxy meningkat. Akumulasi awal memakai ambang sedikit lebih longgar.
    accumulation_ok = accumulation_pressure >= 0.20 and up_volume_ratio >= 0.58 and obv_rising
    accumulation_early = accumulation_pressure >= 0.10 and up_volume_ratio >= 0.53 and obv_rising
    distribution_ok = accumulation_pressure <= -0.10 and up_volume_ratio <= 0.45 and not obv_rising
    if accumulation_ok:
        accumulation_status = "Tekanan beli kuat terindikasi (OHLCV)"
    elif accumulation_early:
        accumulation_status = "Akumulasi awal terindikasi (OHLCV)"
    elif distribution_ok:
        accumulation_status = "Tekanan jual terindikasi (OHLCV)"
    else:
        accumulation_status = "Netral / belum terkonfirmasi"

    liquidity_ok = baseline_liquidity_ok and today_turnover_ok
    # Batas kesegaran otomatis: 10 menit untuk timeframe 5m, 20 menit untuk 15m.
    freshness_limit = 10 if interval == "5m" else 20
    candle_fresh = age_minutes is not None and age_minutes <= freshness_limit
    distance_vwap = abs(price / vwap_now - 1) * 100 if vwap_now and np.isfinite(vwap_now) else 99

    score = 0
    score += 20 if daily_info["daily_trend"] else 0
    score += 20 if intraday_up else 0
    score += 15 if above_vwap else 0
    score += 10 if macd_bull else 0
    score += 5 if macd_rising else 0
    score += 10 if 50 <= rsi_now <= 68 else (5 if 45 <= rsi_now < 50 or 68 < rsi_now <= 70 else 0)
    score += 10 if np.isfinite(vol_ratio) and vol_ratio >= 1.5 else (5 if np.isfinite(vol_ratio) and vol_ratio >= 1.2 else 0)
    score += 5 if breakout else 0
    score += 5 if liquidity_ok else 0
    score += 10 if accumulation_ok else (5 if accumulation_early else 0)
    score = min(100, score)

    # Entry utama lebih ketat: tren harian dan intraday harus searah,
    # harga dekat VWAP, momentum MACD bullish, dan terjadi breakout candle.
    entry_ok = (daily_info["daily_trend"] and above_vwap and distance_vwap <= 0.8
                and 50 <= rsi_now <= 67 and intraday_up and macd_bull
                and macd_rising and breakout)
    # SELL/EXIT hanya boleh muncul untuk ticker yang dinyatakan dimiliki pengguna.
    owned_tickers = owned_tickers or set()
    ticker_code = ticker.replace(".JK", "").upper()
    is_owned = ticker_code in owned_tickers
    sell_exit_raw = (price < vwap_now and ema9_now < ema20_now and not macd_bull
                     and (distribution_ok or accumulation_pressure < -0.05))
    # Volume nol/invalid membatalkan seluruh sinyal; SELL bukan sinyal short.
    sell_exit = bool(is_owned and market_open and candle_fresh and volume_status.startswith("VOLUME VALID") and sell_exit_raw)
    atr_stop = price - 1.2 * atr_now if atr_now > 0 else price * 0.99
    support_stop = support * 0.998
    stop = max(atr_stop, support_stop)
    if stop >= price or stop <= 0:
        stop = price - max(price * 0.008, atr_now)

    entry_px = round_tick(price, "nearest")
    stop = round_tick(stop, "down")
    risk_per_share = max(entry_px - stop, 0)
    stop_pct = risk_per_share / entry_px * 100 if entry_px > 0 else 99
    tp1 = round_tick(entry_px + risk_per_share, "up")
    tp2 = round_tick(entry_px + 2 * risk_per_share, "up")
    tp3 = round_tick(entry_px + 3 * risk_per_share, "up")

    risk_cash = capital * risk_pct / 100
    # Lot dibatasi oleh risiko dan total modal. Biaya broker aktual dicatat terpisah.
    lot_by_risk = int(risk_cash / (risk_per_share * 100)) if risk_per_share > 0 else 0
    lot_by_cash = int(capital / (entry_px * 100)) if entry_px > 0 else 0
    lots = max(0, min(lot_by_risk, lot_by_cash))
    estimated_risk = lots * 100 * risk_per_share
    estimated_value = lots * 100 * entry_px

    warnings = []
    if not market_open: warnings.append("Pasar di luar sesi reguler")
    if not candle_fresh: warnings.append(f"Data candle usang ({age_minutes:.0f} menit)" if age_minutes is not None else "Waktu candle tidak terbaca")
    if not baseline_liquidity_ok: warnings.append("Rata-rata turnover 20D di bawah Rp1 miliar")
    if not today_turnover_ok: warnings.append("Turnover estimasi hari ini belum mencapai Rp5 miliar")
    elif not buy_turnover_ok: warnings.append("Turnover Rp5–10 miliar: hanya WATCH/EARLY SETUP, belum memenuhi syarat BUY utama Rp10 miliar")
    if not accumulation_ok: warnings.append("Proxy akumulasi kuat belum terkonfirmasi (CLV ≥0,20; volume candle naik ≥58%; OBV proxy meningkat)")
    if not volume_status.startswith("VOLUME VALID"): warnings.append(volume_status)
    if sell_exit_raw and not is_owned: warnings.append("Tekanan jual terindikasi, tetapi ticker belum dicatat sebagai posisi dimiliki; bukan sinyal SELL")
    elif not np.isfinite(vol_ratio) or vol_ratio < 1.0: warnings.append(f"Rata-rata volume 3 candle belum kuat ({vol_ratio:.2f}x < 1,00x)" if np.isfinite(vol_ratio) else "Rasio volume 3 candle tidak tersedia")
    if stop_pct > 2.5: warnings.append("Jarak SL >2,5%: kurang ideal untuk scalping")
    if rsi_now > 70: warnings.append("RSI terlalu panas")
    if distance_vwap > 1.0: warnings.append("Harga terlalu jauh dari VWAP")
    if not entry_ok: warnings.append("Trigger entry belum lengkap")
    if lots == 0: warnings.append("Lot 0: dana/risiko tidak mencukupi")
    if sell_exit: warnings.append("Tekanan turun terkonfirmasi: evaluasi exit posisi; bukan sinyal short")

    # BUY: konfirmasi penuh (turnover >=Rp10 miliar).
    # EARLY BUY: hanya setup awal untuk watchlist, bukan instruksi entry (turnover >=Rp5 miliar).
    volume_window_ok = (volume_status.startswith("VOLUME VALID")
                        and np.isfinite(vol_ratio) and vol_ratio >= 1.2)
    volume_buy_ok = (volume_status.startswith("VOLUME VALID")
                     and np.isfinite(vol_ratio) and vol_ratio >= 1.5)
    early_trigger = (
        above_vwap and distance_vwap <= 1.2 and price > ema9_now > ema20_now
        and 48 <= rsi_now <= 68 and (macd_bull or macd_rising)
    )
    buy_ok = (
        market_open and candle_fresh and liquidity_ok and buy_turnover_ok
        and daily_info["daily_trend"] and accumulation_ok and entry_ok
        and volume_buy_ok and stop_pct <= 2.5 and lots > 0
        and risk_per_share > 0 and score >= 80
    )
    early_buy_ok = (
        market_open and candle_fresh and today_turnover_ok and not buy_ok
        and accumulation_early and early_trigger and volume_window_ok
        and vol_ratio >= 1.2 and stop_pct <= 2.5 and lots > 0
        and risk_per_share > 0 and score >= 65
    )
    if not volume_status.startswith("VOLUME VALID") or not candle_fresh or not market_open:
        signal = "NO TRADE"
    elif sell_exit:
        signal = "SELL / EXIT"
    elif buy_ok:
        signal = "BUY"
    elif early_buy_ok:
        signal = "EARLY BUY"
    elif today_turnover < min_turnover:
        signal = "NO TRADE"
    elif score >= 45 and (above_vwap or intraday_up):
        signal = "WATCH / WAIT"
    else:
        signal = "NO TRADE"

    # EARLY BUY hanya ukuran simulasi setengah lot dan wajib menunggu konfirmasi;
    # jangan diperlakukan sebagai order beli langsung.
    if signal == "EARLY BUY":
        lots = max(1, lots // 2)
        estimated_risk = lots * 100 * risk_per_share
        estimated_value = lots * 100 * entry_px

    return {
        "Kode": ticker.replace(".JK", ""), "Harga entry indikatif": entry_px,
        "VWAP": vwap_now, "Jarak VWAP (%)": distance_vwap,
        "Waktu candle terakhir": last_candle_ts.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "Umur data (menit)": age_minutes, "Data segar": "Ya" if candle_fresh else "Tidak",
        "EMA9": ema9_now, "EMA20 intraday": ema20_now, "RSI intraday": rsi_now,
        "Volume candle terakhir": vol_last_raw,
        "Rata-rata volume 20 candle": vol_avg,
        "Rata-rata volume 3 candle": vol_last_3_raw,
        "Volume x 20 candle (avg 3 candle)": vol_ratio,
        "Volume candle terakhir x baseline": vol_last_ratio,
        "Volume 3 candle x baseline": vol_last3_ratio,
        "Status volume": volume_status,
        "Avg nilai transaksi 20D (Rp)": avg_turnover,
        # Kolom berikut dipakai oleh tabel ranking v1.5; sebelumnya dihitung
        # tetapi belum dimasukkan ke hasil return, sehingga memicu KeyError.
        "Nilai transaksi hari ini (estimasi Rp)": today_turnover,
        "Kategori turnover": turnover_tier,
        "Turnover prioritas BUY lolos": "Ya" if buy_turnover_ok else "Tidak",
        "Status akumulasi": accumulation_status,
        "Proxy akumulasi awal lolos": "Ya" if accumulation_early else "Tidak",
        "Proxy akumulasi kuat lolos": "Ya" if accumulation_ok else "Tidak",
        "Tekanan akumulasi (CLV)": accumulation_pressure,
        "Rasio volume naik hari ini": up_volume_ratio,
        "OBV proxy naik": "Ya" if obv_rising else "Tidak",
        "Turnover hari ini lolos": "Ya" if today_turnover_ok else "Tidak",
        "Ticker dimiliki": "Ya" if is_owned else "Tidak",
        "Tekanan jual terindikasi": "Ya" if sell_exit_raw else "Tidak",
        "Trigger SELL/EXIT": "Ya" if sell_exit else "Tidak",
        "Skor": int(score), "Sinyal": signal,
        "Trend harian": "Uptrend" if daily_info["daily_trend"] else "Belum uptrend",
        "MACD bullish": "Ya" if macd_bull else "Tidak", "Breakout 6 candle": "Ya" if breakout else "Tidak",
        "Stop loss": stop, "SL (%)": stop_pct, "TP1 (1R)": tp1, "TP2 (2R)": tp2, "TP3 (3R)": tp3,
        "Lot estimasi": lots, "Nilai posisi (Rp)": estimated_value,
        "Risiko estimasi (Rp)": estimated_risk,
        "Catatan": "; ".join(warnings) if warnings else ("BUY terkonfirmasi menurut filter sistem" if signal == "BUY" else "Setup awal; tunggu konfirmasi" if signal == "EARLY BUY" else "Belum ada pemicu transaksi"),
        "Interval": interval
    }

with st.sidebar:
    st.header("⚙️ Pengaturan Scalping")
    capital = st.number_input("Modal trading (Rp)", min_value=1_000_000, value=DEFAULT_CAPITAL, step=500_000, format="%d")
    risk_pct = st.slider("Risiko per transaksi (%)", 0.5, 2.0, DEFAULT_RISK, 0.25)
    min_turnover = MIN_DAILY_TURNOVER
    st.markdown("**Filter turnover bertingkat**")
    st.caption("Turnover estimasi <Rp5 miliar: NO TRADE • Rp5–10 miliar: WATCH/EARLY BUY (belum entry) • ≥Rp10 miliar: baru memenuhi syarat turnover untuk BUY; tetap wajib lolos seluruh konfirmasi.")
    shortlist_size = st.selectbox("Maksimal saham diperiksa", [10, 20, 30, 40, 50], index=2)
    interval_choice = st.selectbox("Timeframe", ["5 menit (utama)", "15 menit (alternatif)"], index=0)
    owned_text = st.text_input("Ticker yang dimiliki (opsional, pisahkan koma)", placeholder="Contoh: BBCA, ANTM")
    owned_tickers = {x.strip().upper().replace(".JK", "") for x in owned_text.split(",") if x.strip()}
    uploaded = st.file_uploader("Upload CSV hasil validasi Yahoo", type=["csv"])
    scan = st.button("🚀 SCAN SCALPING", type="primary", use_container_width=True)
    st.caption("SELL/EXIT hanya untuk ticker yang Anda isi sebagai posisi dimiliki. Volume nol/invalid atau candle usang otomatis NO TRADE. Data Yahoo bukan feed real-time.")

# Load the user's validated universe file from the same repository if present.
try:
    if uploaded is not None:
        uploaded.seek(0)
        universe = normalize_validation_file(pd.read_csv(uploaded))
        source_label = "CSV hasil validasi yang diunggah"
    elif Path("universe_validasi_scalping.csv").exists():
        universe = normalize_validation_file(pd.read_csv("universe_validasi_scalping.csv"))
        source_label = "universe_validasi_scalping.csv di repository"
    else:
        universe = pd.DataFrame(columns=["ticker", "kode", "last_data"])
        source_label = "Belum ada CSV"
except Exception as exc:
    st.error(f"Gagal membaca universe: {exc}")
    st.stop()

market_open_now, market_label = market_status_now()
st.subheader("Konfigurasi dan sumber data")
c1, c2, c3 = st.columns(3)
c1.metric("Ticker tersedia", f"{len(universe):,}")
c2.metric("Modal", f"Rp{capital:,.0f}")
c3.metric("Risiko maksimum per transaksi", f"Rp{capital*risk_pct/100:,.0f}")
st.caption(f"Sumber universe: {source_label}. Ticker hanya berasal dari baris berstatus TERSEDIA pada file validasi.")
if market_open_now:
    st.success(f"Status waktu lokal: {market_label} • {datetime.now(JAKARTA).strftime('%d-%m-%Y %H:%M:%S WIB')}")
else:
    st.warning(f"Status waktu lokal: {market_label} • Sinyal BUY dinonaktifkan sampai sesi reguler. Kalender libur bursa tidak terhubung.")
st.info(
    "Shortlist memakai rata-rata turnover 20D ≥Rp1 miliar. Turnover intraday <Rp5 miliar ditolak; Rp5–10 miliar hanya WATCH/EARLY BUY (setup awal, bukan entry); BUY mensyaratkan ≥Rp10 miliar, "
    "tren harian dan intraday searah, breakout, proxy akumulasi kuat (CLV ≥0,20 + volume candle naik ≥58% + OBV proxy naik), rata-rata volume 3 candle ≥1,50x, VWAP/EMA/MACD bullish, dan candle segar. "
    "Semua metrik akumulasi adalah proxy OHLCV, bukan data broker atau bukti bandar. Candle volume nol/invalid tidak boleh menghasilkan BUY maupun SELL."
)

if scan:
    # Hapus hasil sebelumnya agar hasil scan kosong tidak menampilkan sinyal lama.
    st.session_state.pop("scalp_results", None)
    st.session_state.pop("scan_time", None)
    st.session_state.pop("scan_interval", None)
    # Setiap klik SCAN memaksa pengambilan data baru; mencegah cache lama dianggap real-time.
    st.cache_data.clear()
    if universe.empty:
        st.error("Universe kosong. Upload file validasi atau letakkan universe_validasi_scalping.csv di repository.")
    else:
        tickers = universe["ticker"].dropna().astype(str).unique().tolist()
        progress = st.progress(0)
        status = st.empty()
        st.subheader("🔎 Diagnostik proses pemindaian")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Ticker universe", len(tickers))
        status.write(f"1/3 • Mengambil data harian untuk {len(tickers)} ticker...")
        daily_map, daily_diag = download_daily(tuple(tickers))
        d2.metric("Data harian berhasil", len(daily_map))
        daily_rows = []
        daily_quality_errors = []
        for ticker, frame in daily_map.items():
            try:
                info = daily_quality(frame)
                info["ticker"] = ticker
                daily_rows.append(info)
            except Exception as exc:
                daily_quality_errors.append({"Tahap":"Kualitas harian","Ticker":ticker,"Status":"GAGAL ANALISIS","Baris":len(frame),"Detail":f"{type(exc).__name__}: {exc}"[:240]})
        daily_df = pd.DataFrame(daily_rows)
        diag_all = list(daily_diag) + daily_quality_errors

        if daily_df.empty:
            d3.metric("Lolos likuiditas", 0)
            d4.metric("Intraday berhasil", 0)
            progress.empty()
            status.empty()
            st.error("Tidak ada data harian yang valid. Periksa log diagnostik di bawah; masalah terjadi sebelum filter intraday.")
        else:
            daily_before_filter = len(daily_df)
            # Shortlist awal memakai rata-rata turnover 20D >= Rp1 miliar.
            # Ambang Rp10 miliar diterapkan pada turnover intraday hari berjalan di analyze_intraday.
            daily_df = daily_df[daily_df["avg_turnover"] >= 1_000_000_000].copy()
            d3.metric("Lolos likuiditas 20D (≥Rp1 miliar)", len(daily_df))
            if daily_df.empty:
                d4.metric("Intraday berhasil", 0)
                progress.empty()
                status.empty()
                st.warning(f"Ada {daily_before_filter} ticker dengan data harian, tetapi tidak ada yang mencapai rata-rata nilai transaksi 20D Rp1 miliar.")
            else:
                daily_df = daily_df.sort_values(["daily_trend", "avg_turnover"], ascending=[False, False])
                shortlist = daily_df.head(shortlist_size)["ticker"].tolist()
                progress.progress(0.45)
                interval = "5m" if interval_choice.startswith("5") else "15m"
                status.write(f"2/3 • Mengambil data intraday {interval_choice} untuk {len(shortlist)} kandidat...")
                intra_map, intra_diag = download_intraday(tuple(shortlist), interval)
                diag_all.extend(intra_diag)
                d4.metric("Intraday berhasil", len(intra_map))
                results, analysis_diag = [], []
                daily_lookup = daily_df.set_index("ticker").to_dict("index")
                now_check = datetime.now(JAKARTA)
                for i, ticker in enumerate(shortlist):
                    frame = intra_map.get(ticker)
                    if frame is None or frame.empty:
                        analysis_diag.append({"Tahap":"Analisis intraday","Ticker":ticker,"Status":"TIDAK ADA DATA","Baris":0,"Detail":"Unduhan intraday tidak menghasilkan candle"})
                    else:
                        try:
                            x, last_ts, age = completed_intraday_frame(frame, interval, now_check)
                            if len(x) < 25:
                                analysis_diag.append({"Tahap":"Analisis intraday","Ticker":ticker,"Status":"CANDLE KURANG","Baris":len(x),"Detail":"Minimal 25 candle selesai diperlukan"})
                            else:
                                row = analyze_intraday(ticker, frame, daily_lookup[ticker], capital, risk_pct, interval, market_open_now, min_turnover, BUY_DAILY_TURNOVER, owned_tickers)
                                if row:
                                    row["Interval"] = interval
                                    results.append(row)
                                    analysis_diag.append({"Tahap":"Analisis intraday","Ticker":ticker,"Status":"DIPROSES","Baris":len(x),"Detail":row.get("Catatan","")[:240]})
                                else:
                                    analysis_diag.append({"Tahap":"Analisis intraday","Ticker":ticker,"Status":"DITOLAK","Baris":len(x),"Detail":"Candle terakhir belum selesai atau data tidak cukup"})
                        except Exception as exc:
                            analysis_diag.append({"Tahap":"Analisis intraday","Ticker":ticker,"Status":"GAGAL ANALISIS","Baris":len(frame),"Detail":f"{type(exc).__name__}: {exc}"[:240]})
                    progress.progress(0.45 + 0.55 * ((i+1)/max(1, len(shortlist))))
                diag_all.extend(analysis_diag)
                progress.empty()
                status.empty()
                if results:
                    out = pd.DataFrame(results).sort_values(["Skor", "Avg nilai transaksi 20D (Rp)"], ascending=[False, False])
                    st.session_state["scalp_results"] = out
                    st.session_state["scan_time"] = datetime.now(JAKARTA).strftime("%Y-%m-%d %H:%M:%S WIB")
                    st.session_state["scan_interval"] = interval
                    st.success(f"Pemindaian selesai: {len(out)} saham diproses dari {len(shortlist)} kandidat shortlist.")
                else:
                    st.warning("Belum ada baris analisis intraday yang valid. Periksa log: kemungkinan data Yahoo kosong, candle belum selesai, atau jumlah candle kurang. Ini berbeda dari kondisi 0 BUY; jika baris analisis ada, sistem tetap menampilkan WATCH/NO TRADE.")
        if diag_all:
            diag_df = pd.DataFrame(diag_all)
            st.markdown("#### Log diagnostik per ticker")
            st.dataframe(diag_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download log diagnostik CSV",
                diag_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="golden_smart_money_diagnostic.csv",
                mime="text/csv"
            )

if "scalp_results" in st.session_state:
    df = st.session_state["scalp_results"].copy()
    st.subheader("🏆 Ranking kandidat scalping")
    st.caption(f"Waktu scan: {st.session_state.get('scan_time','-')} • Interval: {st.session_state.get('scan_interval','-')} • BUY: turnover ≥Rp10 miliar + tren harian/intraday + akumulasi kuat + breakout + volume ≥1,50x; EARLY BUY: setup awal ≥Rp5 miliar, bukan sinyal entry")
    candidates = df[df["Sinyal"] == "BUY"]
    a, b, c, d = st.columns(4)
    a.metric("BUY", len(candidates))
    b.metric("SELL / EXIT", int((df["Sinyal"] == "SELL / EXIT").sum()))
    c.metric("EARLY BUY", int((df["Sinyal"] == "EARLY BUY").sum()))
    d.metric("Watch / No Trade", int(df["Sinyal"].isin(["WATCH / WAIT", "NO TRADE"]).sum()))
    signal_priority = {"BUY": 0, "EARLY BUY": 1, "SELL / EXIT": 2, "WATCH / WAIT": 3, "NO TRADE": 4}
    df["_prioritas"] = df["Sinyal"].map(signal_priority).fillna(9)
    df = df.sort_values(["_prioritas", "Skor", "Avg nilai transaksi 20D (Rp)"], ascending=[True, False, False]).drop(columns=["_prioritas"])
    st.session_state["scalp_results"] = df
    top5 = df.head(5)
    st.markdown("#### ⭐ Top 5 kandidat hasil ranking")
    # Defensive guard: pastikan kolom tampilan tersedia sebelum memilih kolom.
    display_cols = ["Kode", "Harga entry indikatif", "Sinyal", "Skor", "RSI intraday",
                    "Volume x 20 candle (avg 3 candle)", "Status volume", "Nilai transaksi hari ini (estimasi Rp)",
                    "Kategori turnover", "Status akumulasi", "Tekanan akumulasi (CLV)", "OBV proxy naik", "Waktu candle terakhir",
                    "Stop loss", "TP1 (1R)", "TP2 (2R)", "TP3 (3R)", "Lot estimasi",
                    "Risiko estimasi (Rp)", "Catatan"]
    for col in display_cols:
        if col not in top5.columns:
            top5[col] = "Tidak tersedia"
    st.dataframe(
        top5[display_cols],
        use_container_width=True, hide_index=True
    )
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Harga entry indikatif": st.column_config.NumberColumn(format="Rp %.2f"),
            "Jarak VWAP (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "VWAP": st.column_config.NumberColumn(format="Rp %.2f"),
            "Stop loss": st.column_config.NumberColumn(format="Rp %.2f"),
            "TP1 (1R)": st.column_config.NumberColumn(format="Rp %.2f"),
            "TP2 (2R)": st.column_config.NumberColumn(format="Rp %.2f"),
            "TP3 (3R)": st.column_config.NumberColumn(format="Rp %.2f"),
            "Skor": st.column_config.ProgressColumn(min_value=0, max_value=100),
            "Volume x 20 candle (avg 3 candle)": st.column_config.NumberColumn(format="%.2fx"),
            "Volume candle terakhir x baseline": st.column_config.NumberColumn(format="%.2fx"),
            "Volume 3 candle x baseline": st.column_config.NumberColumn(format="%.2fx"),
            "Avg nilai transaksi 20D (Rp)": st.column_config.NumberColumn(format="Rp %.0f"),
            "Nilai posisi (Rp)": st.column_config.NumberColumn(format="Rp %.0f"),
            "Risiko estimasi (Rp)": st.column_config.NumberColumn(format="Rp %.0f"),
        }
    )
    st.download_button(
        "⬇️ Download hasil scan scalping CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_scan_scalping.csv",
        mime="text/csv"
    )
    st.subheader("📋 Rencana transaksi kandidat")
    st.caption("BUY memerlukan turnover estimasi ≥Rp10 miliar dan konfirmasi penuh. EARLY BUY adalah setup awal untuk dipantau, bukan perintah entry; tunggu breakout/konfirmasi. SELL/EXIT hanya untuk saham yang Anda tandai dimiliki. Data OHLCV bukan bukti broker flow/bandar.")
    selectable = df[df["Sinyal"].isin(["BUY", "EARLY BUY", "SELL / EXIT", "WATCH / WAIT"])]
    if not selectable.empty:
        choice = st.selectbox("Pilih saham", selectable["Kode"].tolist())
        row = selectable[selectable["Kode"] == choice].iloc[0]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Entry indikatif", f"Rp{row['Harga entry indikatif']:,.0f}")
        k2.metric("Stop loss", f"Rp{row['Stop loss']:,.0f}")
        k3.metric("TP1 (1R)", f"Rp{row['TP1 (1R)']:,.0f}")
        k4.metric("TP2 (2R)", f"Rp{row['TP2 (2R)']:,.0f}")
        k5.metric("TP3 (3R)", f"Rp{row['TP3 (3R)']:,.0f}")
        st.write(
            f"**Estimasi {int(row['Lot estimasi']):,} lot** • Nilai posisi Rp{row['Nilai posisi (Rp)']:,.0f} "
            f"• Risiko terukur Rp{row['Risiko estimasi (Rp)']:,.0f}"
        )
        st.write(f"Catatan: {row['Catatan']}")
    else:
        st.info("Belum ada kandidat BUY atau WATCH. Jangan memaksakan transaksi; tunggu setup yang memenuhi filter.")

st.divider()
st.caption(
    "GOLDEN SMART MONEY AI • Scalping v2.0 Precision Filter. Risiko default 1% = Rp100.000 dari modal Rp10 juta. "
    "Lot dibatasi risiko dan modal. Estimasi risiko belum memasukkan biaya broker dan slippage aktual."
)

st.divider()
st.subheader("📒 Trading Journal")
st.caption("Unduh template untuk mencatat transaksi aktual. Isi biaya aktual berdasarkan konfirmasi broker; aplikasi tidak mengirim order.")
journal_template = pd.DataFrame(columns=[
    "Tanggal", "Kode", "Arah", "Entry aktual", "Exit aktual", "Lot",
    "Stop loss rencana", "TP rencana", "Biaya broker", "P/L bersih", "Catatan"
])
st.download_button(
    "⬇️ Download template Trading Journal",
    journal_template.to_csv(index=False).encode("utf-8"),
    file_name="golden_smart_money_trading_journal.csv",
    mime="text/csv"
)
