import io
from datetime import datetime, date
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="GOLDEN SMART MONEY AI | Swing Hybrid", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 10px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

TZ = ZoneInfo("Asia/Jakarta")
DEFAULT_CAPITAL = 10_000_000
DEFAULT_RISK = 1.0
MIN_TURNOVER_WATCH = 5_000_000_000
MIN_TURNOVER_BUY = 10_000_000_000
MAX_DATA_AGE_DAYS = 7
MAX_HOLDING_DAYS = 30

st.title("📈 GOLDEN SMART MONEY AI v3.2 — SWING HYBRID 7–30 HARI")
st.caption("Hybrid: akumulasi proxy OHLCV + tren harian/mingguan + breakout/pullback + ATR risk management")
st.warning("Alat bantu analisis, bukan robot auto-trading. Data Yahoo Finance dapat terlambat/tidak lengkap. Akumulasi adalah proxy OHLCV, bukan broker summary, foreign flow, atau bukti aktivitas bandar. Periksa harga, antrean, berita, dan laporan emiten sebelum transaksi.")


def safe_float(value, default=np.nan):
    try:
        x = float(value)
        return x if np.isfinite(x) else default
    except Exception:
        return default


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
    if direction == "down": return float(np.floor(units + 1e-10) * tick)
    if direction == "up": return float(np.ceil(units - 1e-10) * tick)
    return float(round(units) * tick)


def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100/(1+rs)).fillna(50)


def calc_atr(frame, period=14):
    prev = frame.Close.shift(1)
    tr = pd.concat([(frame.High-frame.Low), (frame.High-prev).abs(), (frame.Low-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def normalize_universe(frame):
    x = frame.copy()
    x.columns = [str(c).strip().lower() for c in x.columns]
    if "ticker yahoo" in x.columns:
        x["ticker"] = x["ticker yahoo"].astype(str).str.strip().str.upper()
    if "status data" in x.columns:
        x = x[x["status data"].astype(str).str.upper().str.strip().isin(["TERSEDIA", "AVAILABLE", "OK"])]
    if "ticker" not in x.columns:
        if "kode" in x.columns:
            x["ticker"] = x["kode"].astype(str).str.strip().str.upper().str.replace(r"\.JK$", "", regex=True) + ".JK"
        else:
            raise ValueError("CSV harus memiliki kolom Ticker Yahoo, ticker, atau Kode.")
    x["ticker"] = x["ticker"].astype(str).str.strip().str.upper()
    x.loc[~x.ticker.str.endswith(".JK"), "ticker"] = x.loc[~x.ticker.str.endswith(".JK"), "ticker"] + ".JK"
    x = x[x.ticker.str.match(r"^[A-Z0-9]+\.JK$")].drop_duplicates("ticker")
    x["kode"] = x.ticker.str.replace(".JK", "", regex=False)
    return x[["ticker", "kode"]].reset_index(drop=True)


def extract_frame(data, ticker):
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
    else:
        out = data.copy()
    if out is None or out.empty:
        return pd.DataFrame()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [next((str(v) for v in col if str(v).title() in ["Open", "High", "Low", "Close", "Volume"]), str(col[-1])) for col in out.columns]
    out.columns = [str(c).strip().title() for c in out.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in out.columns for c in required):
        return pd.DataFrame()
    out = out[required].copy()
    for c in required:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["Close"]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out[(out.Close > 0) & (out.Volume >= 0)]
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def download_daily_data(tickers):
    results, diagnostics = {}, []
    tickers = list(tickers)
    for start in range(0, len(tickers), 10):
        batch = tickers[start:start+10]
        raw, batch_error = None, ""
        try:
            raw = yf.download(tickers=batch, period="2y", interval="1d", auto_adjust=True,
                              group_by="ticker", progress=False, threads=False, timeout=25)
        except Exception as exc:
            batch_error = f"{type(exc).__name__}: {exc}"
        missing = []
        for ticker in batch:
            f = extract_frame(raw, ticker)
            if len(f) >= 220:
                results[ticker] = f
                diagnostics.append({"Ticker": ticker, "Status": "OK", "Baris harian": len(f), "Detail": "Batch download"})
            else:
                missing.append(ticker)
        for ticker in missing:
            try:
                hist = yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=True, timeout=25)
                f = extract_frame(hist, ticker)
                if len(f) >= 220:
                    results[ticker] = f
                    diagnostics.append({"Ticker": ticker, "Status": "OK-RETRY", "Baris harian": len(f), "Detail": "Fallback individual"})
                else:
                    diagnostics.append({"Ticker": ticker, "Status": "DATA KURANG/KOSONG", "Baris harian": len(f), "Detail": batch_error or "Riwayat harian kurang dari 220 baris; MA200 tidak stabil"})
            except Exception as exc:
                diagnostics.append({"Ticker": ticker, "Status": "GAGAL", "Baris harian": 0, "Detail": f"{type(exc).__name__}: {exc}"[:200]})
    return results, diagnostics


def calc_daily_features(frame):
    x = frame.copy()
    c, h, l, o, v = x.Close, x.High, x.Low, x.Open, x.Volume
    x["EMA20"] = c.ewm(span=20, adjust=False).mean()
    x["MA50"] = c.rolling(50).mean()
    x["MA200"] = c.rolling(200).mean()
    x["RSI14"] = calc_rsi(c, 14)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    x["MACD"] = macd
    x["MACD_SIGNAL"] = signal
    x["MACD_HIST"] = macd - signal
    x["ATR14"] = calc_atr(x, 14)
    x["TURNOVER"] = c * v
    x["VOL_AVG20"] = v.shift(1).rolling(20).mean()
    x["TURNOVER_AVG20"] = x.TURNOVER.shift(1).rolling(20).mean()
    # Akumulasi hanya indikasi dari OHLCV: CMF, OBV, dan porsi volume candle naik.
    spread = (h-l).replace(0, np.nan)
    mfm = ((2*c-h-l) / spread).clip(-1, 1).fillna(0)
    mfv = mfm * v
    x["CMF20"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    x["CMF20_PREV5"] = x["CMF20"].shift(5)
    direction = np.sign(c.diff()).fillna(0)
    x["OBV"] = (direction * v).cumsum()
    x["OBV_RISING"] = x.OBV > x.OBV.shift(20)
    x["OBV_FALLING"] = x.OBV < x.OBV.shift(20)
    x["UP_VOLUME_RATIO"] = v.where(c >= o, 0).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    x["HIGH20_PREV"] = h.shift(1).rolling(20).max()
    x["LOW20"] = l.rolling(20).min()
    x["EMA20_RISING"] = x.EMA20 > x.EMA20.shift(5)
    return x


def weekly_trend(frame):
    w = frame[["Open", "High", "Low", "Close", "Volume"]].resample("W-FRI").agg({
        "Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"
    }).dropna(subset=["Close"])
    # Jangan gunakan candle minggu berjalan yang belum selesai untuk konfirmasi weekly.
    if len(w) and w.index[-1].date() > pd.Timestamp(frame.index[-1]).date():
        w = w.iloc[:-1]
    if len(w) < 25:
        return False, np.nan, np.nan, "Data mingguan belum cukup"
    wema10 = w.Close.ewm(span=10, adjust=False).mean()
    wema20 = w.Close.ewm(span=20, adjust=False).mean()
    ok = bool(w.Close.iloc[-1] > wema10.iloc[-1] > wema20.iloc[-1])
    return ok, safe_float(wema10.iloc[-1]), safe_float(wema20.iloc[-1]), str(w.index[-1].date())


def analyze_swing(ticker, frame, capital, risk_pct, min_turnover_watch, owned, holding_days, owned_entry_prices):
    if len(frame) < 220:
        return None
    x = calc_daily_features(frame).dropna(subset=["Close"])
    if len(x) < 200:
        return None
    r = x.iloc[-1]
    price = safe_float(r.Close)
    if not np.isfinite(price) or price <= 0:
        return None
    avg_turnover = safe_float(r.TURNOVER_AVG20, 0)
    avg_vol = safe_float(r.VOL_AVG20, 0)
    vol_ratio = safe_float(r.Volume / avg_vol, 0) if avg_vol > 0 else 0
    rsi_now = safe_float(r.RSI14, 50)
    ema20, ma50, ma200 = safe_float(r.EMA20), safe_float(r.MA50), safe_float(r.MA200)
    macd_bull = bool(r.MACD > r.MACD_SIGNAL)
    macd_rising = bool(r.MACD_HIST > x.MACD_HIST.iloc[-2]) if len(x) > 1 else False
    ema20_rising = bool(r.EMA20_RISING) if pd.notna(r.EMA20_RISING) else False

    # Trend dibagi menjadi strong dan developing agar sistem tidak terlalu kaku.
    daily_strong = bool(price > ema20 > ma50 > ma200)
    daily_developing = bool(price > ema20 > ma50 and ema20_rising)
    weekly_ok, weekly_ema10, weekly_ema20, weekly_asof = weekly_trend(frame)
    trend_alignment = daily_developing and weekly_ok

    cmf = safe_float(r.CMF20, 0)
    cmf_prev = safe_float(r.CMF20_PREV5, 0)
    obv_rising = bool(r.OBV_RISING) if pd.notna(r.OBV_RISING) else False
    obv_falling = bool(r.OBV_FALLING) if pd.notna(r.OBV_FALLING) else False
    up_vol_ratio = safe_float(r.UP_VOLUME_RATIO, 0)
    cmf_improving = cmf > cmf_prev
    accumulation_strong = cmf >= 0.05 and obv_rising and up_vol_ratio >= 0.52
    accumulation_early = (cmf > 0 and obv_rising and up_vol_ratio >= 0.48) or (cmf >= 0.03 and cmf_improving and up_vol_ratio >= 0.50)
    distribution = cmf <= -0.05 and obv_falling and up_vol_ratio < 0.45
    if accumulation_strong:
        acc_status = "Akumulasi kuat terindikasi (proxy OHLCV)"
    elif accumulation_early:
        acc_status = "Akumulasi awal terindikasi (proxy OHLCV)"
    elif distribution:
        acc_status = "Tekanan jual terindikasi (proxy OHLCV)"
    else:
        acc_status = "Netral / belum terkonfirmasi"

    turnover_watch = avg_turnover >= min_turnover_watch
    turnover_buy = avg_turnover >= MIN_TURNOVER_BUY
    if avg_turnover < MIN_TURNOVER_WATCH:
        turnover_tier = "DI BAWAH Rp5 MILIAR"
    elif avg_turnover < MIN_TURNOVER_BUY:
        turnover_tier = "WATCH Rp5–10 MILIAR"
    else:
        turnover_tier = "PRIORITAS ≥Rp10 MILIAR"

    high20 = safe_float(r.HIGH20_PREV, np.nan)
    breakout = bool(np.isfinite(high20) and price > high20 and vol_ratio >= 1.20)
    distance_ema20 = abs(price / ema20 - 1) * 100 if ema20 > 0 else 99
    pullback_setup = bool(price >= ema20 and distance_ema20 <= 3.0 and macd_bull and 45 <= rsi_now <= 68)
    momentum_ok = 48 <= rsi_now <= 68 and macd_bull and (macd_rising or ema20_rising)

    # Skor 100 poin; bukan probabilitas profit.
    score = 0
    score += 15 if daily_strong else (10 if daily_developing else (4 if price > ema20 else 0))
    score += 15 if weekly_ok else 0
    score += 10 if macd_bull else 0
    score += 5 if macd_rising else 0
    score += 10 if 50 <= rsi_now <= 68 else (5 if 45 <= rsi_now < 50 or 68 < rsi_now <= 72 else 0)
    score += 15 if accumulation_strong else (9 if accumulation_early else 0)
    score += 10 if vol_ratio >= 1.20 else (6 if vol_ratio >= 0.80 else 0)
    score += 10 if breakout else (8 if pullback_setup else 0)
    score += 10 if turnover_buy else (6 if turnover_watch else 0)
    score = int(min(100, score))

    # Stop di bawah kombinasi ATR/support; jika terlalu lebar, lot otomatis mengecil.
    atr_now = safe_float(r.ATR14, price * 0.03)
    swing_low = safe_float(r.LOW20, price * 0.90)
    stop_raw = min(price - 2.0 * atr_now, swing_low * 0.995)
    if not np.isfinite(stop_raw) or stop_raw <= 0 or stop_raw >= price:
        stop_raw = price - max(2.0 * atr_now, price * 0.05)
    entry = round_tick(price, "nearest")
    stop = round_tick(stop_raw, "down")
    risk_per_share = max(entry - stop, 0)
    stop_pct = risk_per_share / entry * 100 if entry > 0 else 99
    tp1 = round_tick(entry + 1.5 * risk_per_share, "up")
    tp2 = round_tick(entry + 2.5 * risk_per_share, "up")
    tp3 = round_tick(entry + 3.0 * risk_per_share, "up")
    risk_cash = capital * risk_pct / 100
    lot_risk = int(risk_cash / (risk_per_share * 100)) if risk_per_share > 0 else 0
    lot_capital = int(capital / (entry * 100)) if entry > 0 else 0
    lots = max(0, min(lot_risk, lot_capital))
    position_value = lots * 100 * entry
    risk_est = lots * 100 * risk_per_share

    # Data yang terlalu lama tidak boleh menghasilkan sinyal entry/exit otomatis.
    last_date = pd.Timestamp(frame.index[-1]).date()
    today = datetime.now(TZ).date()
    data_age = max(0, (today - last_date).days)
    data_fresh = data_age <= MAX_DATA_AGE_DAYS

    code = ticker.replace(".JK", "")
    is_owned = code in owned
    days_held = holding_days.get(code)
    time_exit = bool(is_owned and days_held is not None and days_held >= MAX_HOLDING_DAYS)
    owned_avg = safe_float(owned_entry_prices.get(code), np.nan)
    owned_stop = round_tick(owned_avg - 2.0 * atr_now, "down") if np.isfinite(owned_avg) and owned_avg > 0 else np.nan
    stop_breached = bool(np.isfinite(owned_stop) and price <= owned_stop)
    technical_exit = bool(price < ema20 and not macd_bull and distribution)
    exit_signal = bool(data_fresh and is_owned and (stop_breached or technical_exit or time_exit))

    # Hybrid: BUY perlu konfirmasi penuh; EARLY BUY adalah setup awal, bukan entry otomatis.
    buy_signal = bool(data_fresh and turnover_buy and daily_developing and weekly_ok and momentum_ok and
                       accumulation_strong and (breakout or pullback_setup) and vol_ratio >= 1.20 and stop_pct <= 12)
    early_signal = bool(data_fresh and not buy_signal and turnover_watch and weekly_ok and
                         (daily_developing or (price > ema20 and ema20_rising)) and
                         (accumulation_early or accumulation_strong) and
                         (pullback_setup or (price > ema20 and macd_bull)) and
                         45 <= rsi_now <= 70 and vol_ratio >= 0.80 and stop_pct <= 15)

    if not data_fresh:
        signal = "DATA STALE"
    elif exit_signal:
        signal = "SELL / EXIT"
    elif buy_signal:
        signal = "BUY"
    elif early_signal:
        signal = "EARLY BUY"
    elif turnover_watch and (daily_developing or weekly_ok):
        signal = "WATCH / WAIT"
    else:
        signal = "NO TRADE"

    reasons = []
    if not data_fresh: reasons.append(f"data terakhir berumur {data_age} hari; tunggu pembaruan data")
    if not turnover_watch: reasons.append("rata-rata transaksi 20D di bawah Rp5 miliar")
    elif not turnover_buy: reasons.append("likuiditas Rp5–10 miliar: watch/early setup, belum memenuhi BUY prioritas")
    if not daily_developing: reasons.append("tren harian belum berkembang bullish")
    if not weekly_ok: reasons.append("tren mingguan belum bullish pada candle mingguan selesai")
    if not accumulation_strong: reasons.append("akumulasi kuat belum terkonfirmasi oleh proxy OHLCV")
    if not (breakout or pullback_setup): reasons.append("belum ada breakout 20D atau pullback EMA20 yang valid")
    if vol_ratio < 1.20: reasons.append("volume belum mencapai 1,20x rata-rata 20D")
    if stop_pct > 12: reasons.append("jarak stop loss terlalu lebar untuk kriteria BUY")
    if time_exit: reasons.append("holding mencapai 30 hari bursa; evaluasi keluar")
    if not reasons: reasons.append("konfirmasi hybrid utama terpenuhi")

    return {
        "Kode": code, "Harga terakhir": price, "Sinyal": signal, "Skor": score,
        "Horizon target (hari bursa)": "7–30", "Hari dimiliki (input)": days_held if days_held is not None else "Belum diisi",
        "Umur data (hari kalender)": data_age, "Data segar": "Ya" if data_fresh else "Tidak",
        "Avg nilai transaksi 20D (Rp)": avg_turnover, "Kategori likuiditas": turnover_tier,
        "Tren harian": "BULLISH KUAT" if daily_strong else ("BULLISH BERKEMBANG" if daily_developing else "BELUM BULLISH"),
        "Tren mingguan": "BULLISH" if weekly_ok else "BELUM BULLISH", "Tanggal konfirmasi weekly": weekly_asof,
        "EMA20": ema20, "MA50": ma50, "MA200": ma200,
        "RSI14": rsi_now, "MACD bullish": "Ya" if macd_bull else "Tidak",
        "Volume / avg20": vol_ratio, "CMF20 proxy": cmf, "CMF membaik 5D": "Ya" if cmf_improving else "Tidak",
        "OBV naik 20D": "Ya" if obv_rising else "Tidak", "Rasio volume naik 20D": up_vol_ratio,
        "Status akumulasi": acc_status, "Setup": "BREAKOUT 20D" if breakout else ("PULLBACK EMA20" if pullback_setup else "BELUM ADA"),
        "Entry indikatif": entry, "Stop loss": stop, "Stop loss posisi (jika harga beli diisi)": owned_stop, "Risiko SL (%)": stop_pct,
        "TP1 (1.5R)": tp1, "TP2 (2.5R)": tp2, "TP3 (3R)": tp3,
        "Lot estimasi": lots, "Nilai posisi (Rp)": position_value, "Risiko estimasi (Rp)": risk_est,
        "Tanggal data": str(frame.index[-1])[:10], "Catatan": "; ".join(reasons),
        "Weekly EMA10": weekly_ema10, "Weekly EMA20": weekly_ema20,
    }


# Sidebar controls
with st.sidebar:
    st.header("⚙️ Pengaturan Swing")
    capital = st.number_input("Modal trading (Rp)", min_value=1_000_000, max_value=10_000_000_000, value=DEFAULT_CAPITAL, step=500_000)
    risk_pct = st.slider("Risiko per transaksi (%)", min_value=0.25, max_value=2.0, value=DEFAULT_RISK, step=0.25)
    min_turnover_label = st.selectbox("Likuiditas untuk WATCH / EARLY BUY", ["Rp5 miliar (lebih banyak kandidat)", "Rp10 miliar (lebih selektif)"], index=0)
    min_turnover_watch = MIN_TURNOVER_WATCH if min_turnover_label.startswith("Rp5") else MIN_TURNOVER_BUY
    max_scan = st.selectbox("Maksimal saham dianalisis", [30, 50, 100, 200, 615], index=1)
    owned_text = st.text_input("Ticker yang dimiliki (opsional, pisahkan koma)", placeholder="Contoh: BBCA, ANTM")
    owned = {s.strip().upper() for s in owned_text.split(",") if s.strip()}
    holding_text = st.text_input("Hari bursa posisi sudah dipegang (opsional: KODE:HARI)", placeholder="Contoh: BBCA:12, ANTM:31")
    holding_days = {}
    for item in holding_text.split(","):
        if ":" in item:
            code_part, day_part = item.split(":", 1)
            try:
                holding_days[code_part.strip().upper()] = max(0, int(day_part.strip()))
            except ValueError:
                pass
    owned_entry_text = st.text_input("Harga rata-rata beli posisi (opsional: KODE:HARGA)", placeholder="Contoh: BBCA:9200, ANTM:1500")
    owned_entry_prices = {}
    for item in owned_entry_text.split(","):
        if ":" in item:
            code_part, price_part = item.split(":", 1)
            try:
                owned_entry_prices[code_part.strip().upper()] = float(price_part.strip().replace(".", "").replace(",", "."))
            except ValueError:
                pass
    uploaded = st.file_uploader("Upload CSV hasil validasi Yahoo / universe BEI", type=["csv"])
    scan_button = st.button("🚀 SCAN SWING HYBRID", type="primary", use_container_width=True)
    st.caption("BUY memerlukan rata-rata transaksi 20D ≥Rp10 miliar. EARLY BUY/WATCH dapat mulai dari ≥Rp5 miliar. SELL/EXIT hanya untuk ticker yang Anda masukkan sebagai kepemilikan. Masukkan harga rata-rata beli untuk menghitung stop posisi.")

st.subheader("Konfigurasi dan sumber data")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modal", f"Rp{capital:,.0f}")
c2.metric("Risiko maksimum/transaksi", f"Rp{capital*risk_pct/100:,.0f}")
c3.metric("Horizon", "7–30 hari")
c4.metric("BUY minimum turnover", "Rp10 miliar")
st.info("Indikator memakai candle harian 2 tahun: EMA20, MA50, MA200, RSI, MACD, ATR, CMF, OBV, dan rata-rata turnover 20 hari. Konfirmasi weekly memakai candle mingguan yang sudah selesai agar tidak berubah-ubah selama minggu berjalan.")
st.caption("Skor adalah skor kesesuaian teknikal 0–100, bukan probabilitas keuntungan. Turnover dihitung sebagai Close × Volume dari Yahoo Finance dan merupakan estimasi.")

if scan_button:
    progress = st.progress(0)
    status = st.empty()
    try:
        if uploaded is not None:
            universe = normalize_universe(pd.read_csv(uploaded))
            source_name = uploaded.name
        else:
            st.error("Upload CSV hasil validasi ticker terlebih dahulu agar sistem memakai universe yang Anda pilih.")
            universe = pd.DataFrame(columns=["ticker", "kode"])
            source_name = "Tidak ada CSV"
        if not universe.empty:
            tickers = universe.ticker.tolist()
            status.write(f"1/3 • Mengambil data harian 2 tahun untuk {len(tickers)} ticker...")
            daily_map, diag = download_daily_data(tuple(tickers))
            progress.progress(0.55)
            if not daily_map:
                st.error("Tidak ada data harian yang berhasil diunduh. Periksa koneksi, status ticker, atau log Yahoo Finance.")
            else:
                liquidity = []
                for ticker, frame in daily_map.items():
                    turnover20 = safe_float((frame.Close * frame.Volume).shift(1).tail(20).mean(), 0)
                    liquidity.append((ticker, turnover20))
                liquidity.sort(key=lambda z: z[1], reverse=True)
                shortlist = [t for t, _ in liquidity[:int(max_scan)]]
                status.write(f"2/3 • Menganalisis tren, akumulasi proxy, dan setup hybrid pada {len(shortlist)} ticker paling likuid...")
                results = []
                for i, ticker in enumerate(shortlist):
                    try:
                        row = analyze_swing(ticker, daily_map[ticker], capital, risk_pct, min_turnover_watch, owned, holding_days, owned_entry_prices)
                        if row:
                            results.append(row)
                            diag.append({"Ticker":ticker,"Status":"DIPROSES","Baris harian":len(daily_map[ticker]),"Detail":row["Sinyal"] + " | " + row["Catatan"][:140]})
                        else:
                            diag.append({"Ticker":ticker,"Status":"ANALISIS GAGAL","Baris harian":len(daily_map[ticker]),"Detail":"Riwayat/indikator kurang dari 200 hari valid"})
                    except Exception as exc:
                        diag.append({"Ticker":ticker,"Status":"ERROR ANALISIS","Baris harian":len(daily_map[ticker]),"Detail":f"{type(exc).__name__}: {exc}"[:200]})
                    progress.progress(0.55 + 0.45*(i+1)/max(1,len(shortlist)))
                if results:
                    out = pd.DataFrame(results)
                    priority = {"BUY":0,"EARLY BUY":1,"SELL / EXIT":2,"WATCH / WAIT":3,"NO TRADE":4,"DATA STALE":5}
                    out["_p"] = out.Sinyal.map(priority).fillna(9)
                    out = out.sort_values(["_p","Skor","Avg nilai transaksi 20D (Rp)"], ascending=[True,False,False]).drop(columns="_p")
                    st.session_state["swing_results"] = out
                    st.session_state["swing_time"] = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S WIB")
                    st.session_state["swing_source"] = source_name
                    st.session_state["swing_diag"] = pd.DataFrame(diag)
                    st.success(f"Scan selesai: {len(out)} saham dianalisis dari {len(tickers)} ticker CSV; shortlist {len(shortlist)} ticker paling likuid.")
                else:
                    st.warning("Data berhasil diunduh tetapi belum ada saham yang dapat dianalisis. Periksa log diagnostik.")
            progress.empty(); status.empty()
    except Exception as exc:
        st.error(f"Pemindaian gagal: {type(exc).__name__}: {exc}")

if "swing_diag" in st.session_state:
    with st.expander("Log diagnostik pemindaian"):
        diag_df = st.session_state["swing_diag"]
        st.dataframe(diag_df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download log diagnostik CSV", diag_df.to_csv(index=False).encode("utf-8-sig"), file_name="golden_smart_money_swing_diagnostic.csv", mime="text/csv")

if "swing_results" in st.session_state:
    df = st.session_state["swing_results"].copy()
    st.subheader("🏆 Ranking kandidat swing hybrid")
    st.caption(f"Waktu scan: {st.session_state.get('swing_time','-')} • Sumber universe: {st.session_state.get('swing_source','-')} • Horizon 7–30 hari bursa")
    a,b,c,d,e = st.columns(5)
    a.metric("BUY", int((df.Sinyal=="BUY").sum()))
    b.metric("EARLY BUY", int((df.Sinyal=="EARLY BUY").sum()))
    c.metric("SELL / EXIT", int((df.Sinyal=="SELL / EXIT").sum()))
    d.metric("WATCH / WAIT", int((df.Sinyal=="WATCH / WAIT").sum()))
    e.metric("NO TRADE / STALE", int(df.Sinyal.isin(["NO TRADE","DATA STALE"]).sum()))
    st.markdown("#### ⭐ Top 10 kandidat hasil ranking")
    show_cols = ["Kode","Harga terakhir","Sinyal","Skor","Horizon target (hari bursa)","Avg nilai transaksi 20D (Rp)","Tren harian","Tren mingguan","RSI14","Volume / avg20","Status akumulasi","Setup","Entry indikatif","Stop loss","Stop loss posisi (jika harga beli diisi)","TP1 (1.5R)","TP2 (2.5R)","TP3 (3R)","Lot estimasi","Risiko estimasi (Rp)","Catatan"]
    st.dataframe(df.head(10)[show_cols], use_container_width=True, hide_index=True,
        column_config={"Harga terakhir":st.column_config.NumberColumn(format="Rp %.2f"),"Avg nilai transaksi 20D (Rp)":st.column_config.NumberColumn(format="Rp %.0f"),"RSI14":st.column_config.NumberColumn(format="%.1f"),"Volume / avg20":st.column_config.NumberColumn(format="%.2fx"),"Entry indikatif":st.column_config.NumberColumn(format="Rp %.2f"),"Stop loss":st.column_config.NumberColumn(format="Rp %.2f"),"TP1 (1.5R)":st.column_config.NumberColumn(format="Rp %.2f"),"TP2 (2.5R)":st.column_config.NumberColumn(format="Rp %.2f"),"TP3 (3R)":st.column_config.NumberColumn(format="Rp %.2f")})
    st.markdown("#### Seluruh hasil analisis")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download hasil scan swing CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_scan_swing_hybrid.csv", mime="text/csv")
    st.subheader("📋 Rencana transaksi swing")
    selectable = df[df.Sinyal.isin(["BUY","EARLY BUY","WATCH / WAIT","SELL / EXIT"])]
    if not selectable.empty:
        code = st.selectbox("Pilih saham", selectable.Kode.tolist())
        row = selectable[selectable.Kode==code].iloc[0]
        k1,k2,k3,k4,k5 = st.columns(5)
        k1.metric("Entry indikatif", f"Rp{row['Entry indikatif']:,.0f}")
        k2.metric("Stop loss", f"Rp{row['Stop loss']:,.0f}")
        k3.metric("TP1 (1.5R)", f"Rp{row['TP1 (1.5R)']:,.0f}")
        k4.metric("TP2 (2.5R)", f"Rp{row['TP2 (2.5R)']:,.0f}")
        k5.metric("TP3 (3R)", f"Rp{row['TP3 (3R)']:,.0f}")
        st.write(f"**Estimasi {int(row['Lot estimasi']):,} lot** • Nilai posisi Rp{row['Nilai posisi (Rp)']:,.0f} • Risiko estimasi Rp{row['Risiko estimasi (Rp)']:,.0f} (belum termasuk biaya dan slippage)")
        st.write(f"**Setup:** {row['Setup']} • **Akumulasi:** {row['Status akumulasi']} • **Catatan:** {row['Catatan']}")
    st.caption("BUY = seluruh konfirmasi utama terpenuhi. EARLY BUY = setup awal yang perlu konfirmasi lanjutan, bukan instruksi beli otomatis. SELL/EXIT hanya untuk saham yang dimasukkan ke daftar kepemilikan; masukkan harga rata-rata beli agar level stop posisi bisa dihitung. Stop loss dan target adalah estimasi teknikal; evaluasi ulang jika harga gap atau data berubah.")

st.divider()
st.caption("GOLDEN SMART MONEY AI v3.2 SWING HYBRID • Default modal Rp10 juta • Risiko default 1% = Rp100.000/transaksi • Analisis data harian dan weekly candle yang telah selesai • OHLCV tidak membuktikan broker flow/bandar.")
st.subheader("📒 Trading Journal")
journal = pd.DataFrame(columns=["Tanggal","Kode","Arah","Entry aktual","Exit aktual","Lot","Stop loss rencana","TP rencana","Biaya broker","P/L bersih","Catatan"])
st.download_button("⬇️ Download template Trading Journal", journal.to_csv(index=False).encode("utf-8-sig"), file_name="golden_smart_money_swing_journal.csv", mime="text/csv")
