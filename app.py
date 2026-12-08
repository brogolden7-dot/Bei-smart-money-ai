import io
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="GOLDEN SMART MONEY AI | Swing", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 10px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

TZ = ZoneInfo("Asia/Jakarta")
DEFAULT_CAPITAL = 10_000_000
DEFAULT_RISK = 1.0
DEFAULT_MIN_TURNOVER = 5_000_000_000
BUY_MIN_TURNOVER = 10_000_000_000
MIN_HOLDING_DAYS = 7
MAX_HOLDING_DAYS = 30

st.title("📈 GOLDEN SMART MONEY AI v3.1 — SWING 7–30 HARI")
st.caption("Swing Trading BEI • Horizon 7–30 hari bursa • Daily + Weekly Trend • Akumulasi Proxy OHLCV • Breakout/Pullback • ATR Risk Management")
st.warning("Alat bantu analisis, bukan robot auto-trading. Data Yahoo Finance dapat terlambat/tidak lengkap. Proxy akumulasi OHLCV bukan broker summary atau bukti bandar. Verifikasi harga, likuiditas, berita, dan laporan emiten sebelum transaksi.")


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
    if direction == "down": return float(np.floor(units) * tick)
    if direction == "up": return float(np.ceil(units) * tick)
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
            raise ValueError("CSV harus memiliki kolom ticker, Ticker Yahoo, atau kode.")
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
            if len(f) >= 60:
                results[ticker] = f
                diagnostics.append({"Ticker": ticker, "Status": "OK", "Baris harian": len(f), "Detail": "Batch download"})
            else:
                missing.append(ticker)
        for ticker in missing:
            try:
                hist = yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=True, timeout=25)
                f = extract_frame(hist, ticker)
                if len(f) >= 60:
                    results[ticker] = f
                    diagnostics.append({"Ticker": ticker, "Status": "OK-RETRY", "Baris harian": len(f), "Detail": "Fallback individual"})
                else:
                    diagnostics.append({"Ticker": ticker, "Status": "DATA KURANG/KOSONG", "Baris harian": len(f), "Detail": batch_error or "Riwayat harian kurang dari 60 baris"})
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
    x["ATR14"] = calc_atr(x, 14)
    x["TURNOVER"] = c * v
    x["VOL_AVG20"] = v.shift(1).rolling(20).mean()
    x["TURNOVER_AVG20"] = x.TURNOVER.shift(1).rolling(20).mean()
    # Chaikin Money Flow 20D dan OBV 20D sebagai proxy akumulasi berbasis OHLCV.
    spread = (h-l).replace(0, np.nan)
    mfm = ((2*c-h-l) / spread).clip(-1, 1).fillna(0)
    mfv = mfm * v
    x["CMF20"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    direction = np.sign(c.diff()).fillna(0)
    x["OBV"] = (direction * v).cumsum()
    x["OBV_RISING"] = x.OBV > x.OBV.shift(20)
    x["UP_VOLUME_RATIO"] = (v.where(c >= o, 0).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan))
    x["HIGH20_PREV"] = h.shift(1).rolling(20).max()
    x["LOW20"] = l.rolling(20).min()
    return x


def weekly_trend(frame):
    w = frame[["Open", "High", "Low", "Close", "Volume"]].resample("W-FRI").agg({
        "Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"
    }).dropna(subset=["Close"])
    if len(w) < 20:
        return False, np.nan, np.nan
    wema10 = w.Close.ewm(span=10, adjust=False).mean()
    wema20 = w.Close.ewm(span=20, adjust=False).mean()
    ok = bool(w.Close.iloc[-1] > wema10.iloc[-1] and wema10.iloc[-1] > wema20.iloc[-1])
    return ok, safe_float(wema10.iloc[-1]), safe_float(wema20.iloc[-1])


def analyze_swing(ticker, frame, capital, risk_pct, min_turnover, owned, holding_days):
    if len(frame) < 60:
        return None
    x = calc_daily_features(frame).dropna(subset=["Close"])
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
    macd_rising = bool(r.MACD > x.MACD.iloc[-2]) if len(x) > 1 else False
    daily_trend = bool(price > ema20 > ma50 > ma200) if np.isfinite(ma200) else bool(price > ema20 > ma50)
    weekly_ok, weekly_ema10, weekly_ema20 = weekly_trend(frame)
    cmf = safe_float(r.CMF20, 0)
    obv_rising = bool(r.OBV_RISING) if pd.notna(r.OBV_RISING) else False
    up_vol_ratio = safe_float(r.UP_VOLUME_RATIO, 0)
    accumulation_strong = cmf >= 0.08 and obv_rising and up_vol_ratio >= 0.55
    accumulation_early = cmf > 0 and obv_rising and up_vol_ratio >= 0.50
    distribution = cmf <= -0.08 and not obv_rising and up_vol_ratio < 0.45
    if accumulation_strong:
        acc_status = "Akumulasi kuat terindikasi (proxy OHLCV)"
    elif accumulation_early:
        acc_status = "Akumulasi awal terindikasi (proxy OHLCV)"
    elif distribution:
        acc_status = "Tekanan jual terindikasi (proxy OHLCV)"
    else:
        acc_status = "Netral / belum terkonfirmasi"

    turnover_ok = avg_turnover >= min_turnover
    turnover_buy = avg_turnover >= BUY_MIN_TURNOVER
    if avg_turnover < 5_000_000_000:
        turnover_tier = "DI BAWAH Rp5 MILIAR"
    elif avg_turnover < 10_000_000_000:
        turnover_tier = "WATCH Rp5–10 MILIAR"
    else:
        turnover_tier = "PRIORITAS ≥Rp10 MILIAR"

    high20 = safe_float(r.HIGH20_PREV, np.nan)
    breakout = bool(np.isfinite(high20) and price > high20 and vol_ratio >= 1.2)
    distance_ema20 = abs(price / ema20 - 1) * 100 if ema20 > 0 else 99
    pullback_setup = bool(price >= ema20 and distance_ema20 <= 2.5 and macd_bull and 48 <= rsi_now <= 65)
    momentum_ok = 50 <= rsi_now <= 68 and macd_bull and macd_rising
    trend_ok = daily_trend and weekly_ok

    score = 0
    score += 20 if daily_trend else (8 if price > ema20 > ma50 else 0)
    score += 15 if weekly_ok else 0
    score += 10 if macd_bull else 0
    score += 5 if macd_rising else 0
    score += 10 if 50 <= rsi_now <= 68 else (5 if 45 <= rsi_now < 50 or 68 < rsi_now <= 72 else 0)
    score += 10 if accumulation_strong else (6 if accumulation_early else 0)
    score += 10 if vol_ratio >= 1.2 else (5 if vol_ratio >= 0.8 else 0)
    score += 10 if breakout else (7 if pullback_setup else 0)
    score += 10 if avg_turnover >= 10_000_000_000 else (6 if avg_turnover >= 5_000_000_000 else 0)
    score = int(min(100, score))

    # Stop swing memakai kombinasi ATR dan support 20 hari; target berbasis R.
    atr_now = safe_float(r.ATR14, price * 0.03)
    swing_low = safe_float(r.LOW20, price * 0.90)
    stop_raw = max(price - 2.0 * atr_now, swing_low * 0.995)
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

    code = ticker.replace(".JK", "")
    is_owned = code in owned
    days_held = holding_days.get(code)
    time_exit = bool(is_owned and days_held is not None and days_held >= MAX_HOLDING_DAYS)
    exit_signal = bool(is_owned and (price < stop or (price < ema20 and not macd_bull and distribution) or time_exit))
    buy_signal = bool(turnover_buy and trend_ok and momentum_ok and accumulation_strong and (breakout or pullback_setup) and vol_ratio >= 1.2 and stop_pct <= 12)
    early_signal = bool(not buy_signal and turnover_ok and trend_ok and accumulation_early and (pullback_setup or (price > ema20 and macd_bull)) and 45 <= rsi_now <= 68 and vol_ratio >= 0.8 and stop_pct <= 15)
    if exit_signal:
        signal = "SELL / EXIT"
    elif buy_signal:
        signal = "BUY"
    elif early_signal:
        signal = "EARLY BUY"
    elif turnover_ok and (daily_trend or weekly_ok):
        signal = "WATCH / WAIT"
    else:
        signal = "NO TRADE"

    reasons = []
    if not daily_trend: reasons.append("tren harian belum bullish penuh")
    if not weekly_ok: reasons.append("tren mingguan belum konfirmasi")
    if not accumulation_strong: reasons.append("akumulasi kuat belum terkonfirmasi")
    if not breakout and not pullback_setup: reasons.append("belum breakout/pullback ideal")
    if vol_ratio < 1.2: reasons.append("volume belum 1,20x")
    if avg_turnover < min_turnover: reasons.append("likuiditas rata-rata 20D di bawah batas")
    if time_exit: reasons.append("batas holding 30 hari bursa tercapai; evaluasi/keluar sesuai rencana")
    if not reasons: reasons.append("seluruh konfirmasi utama terpenuhi")

    return {
        "Kode": code, "Harga terakhir": price, "Sinyal": signal, "Skor": score,
        "Horizon target (hari bursa)": "7–30", "Hari dimiliki (input)": days_held if days_held is not None else "Belum diisi",
        "Avg nilai transaksi 20D (Rp)": avg_turnover, "Kategori likuiditas": turnover_tier,
        "Tren harian": "BULLISH" if daily_trend else "BELUM BULLISH",
        "Tren mingguan": "BULLISH" if weekly_ok else "BELUM BULLISH",
        "EMA20": ema20, "MA50": ma50, "MA200": ma200,
        "RSI14": rsi_now, "MACD bullish": "Ya" if macd_bull else "Tidak",
        "Volume / avg20": vol_ratio, "CMF20 proxy": cmf,
        "OBV naik 20D": "Ya" if obv_rising else "Tidak", "Rasio volume naik 20D": up_vol_ratio,
        "Status akumulasi": acc_status, "Setup": "BREAKOUT 20D" if breakout else ("PULLBACK EMA20" if pullback_setup else "BELUM ADA"),
        "Entry indikatif": entry, "Stop loss": stop, "Risiko SL (%)": stop_pct,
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
    min_turnover_label = st.selectbox("Minimal rata-rata nilai transaksi 20D", ["Rp5 miliar (lebih banyak kandidat)", "Rp10 miliar (lebih likuid)"], index=0)
    min_turnover = 5_000_000_000 if min_turnover_label.startswith("Rp5") else 10_000_000_000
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
    uploaded = st.file_uploader("Upload CSV hasil validasi Yahoo / universe BEI", type=["csv"])
    scan_button = st.button("🚀 SCAN SWING", type="primary", use_container_width=True)
    st.caption("Horizon 7–30 hari bursa. SELL/EXIT hanya untuk ticker yang Anda isi sebagai kepemilikan. Isi hari posisi untuk mengaktifkan batas waktu 30 hari. Sistem tidak mengirim order.")

st.subheader("Konfigurasi dan sumber data")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Modal", f"Rp{capital:,.0f}")
c2.metric("Risiko per transaksi", f"Rp{capital*risk_pct/100:,.0f}")
c3.metric("Risiko (%)", f"{risk_pct:.2f}%")
c4.metric("Ambang likuiditas", "Rp5M" if min_turnover == 5_000_000_000 else "Rp10M")
st.info("Sistem swing memakai candle harian 2 tahun untuk EMA20, MA50, MA200, RSI, MACD, ATR, CMF, OBV, dan rata-rata nilai transaksi 20 hari. Tren mingguan dihitung dari agregasi data harian.")

if scan_button:
    progress = st.progress(0)
    status = st.empty()
    try:
        if uploaded is not None:
            universe = normalize_universe(pd.read_csv(uploaded))
            source_name = uploaded.name
        else:
            fallback = ["BBCA.JK","BBRI.JK","BMRI.JK","BBNI.JK","ANTM.JK","TINS.JK","ICBP.JK","INDF.JK","TLKM.JK","ASII.JK","UNTR.JK","ADRO.JK","PTBA.JK","PGAS.JK","KLBF.JK","AMRT.JK","BRIS.JK","MDKA.JK","EXCL.JK","ISAT.JK"]
            universe = pd.DataFrame({"ticker":fallback})
            universe["kode"] = universe.ticker.str.replace(".JK", "", regex=False)
            source_name = "Watchlist default (upload CSV untuk universe penuh)"
        if universe.empty:
            st.error("CSV tidak berisi ticker yang valid dan berstatus tersedia.")
        else:
            tickers = universe.ticker.tolist()
            status.write(f"1/3 • Mengambil data harian 2 tahun untuk {len(tickers)} ticker...")
            daily_map, diag = download_daily_data(tuple(tickers))
            progress.progress(0.55)
            if not daily_map:
                st.error("Tidak ada data harian yang berhasil diunduh. Periksa koneksi atau CSV ticker.")
            else:
                # Urutkan shortlist berdasarkan rata-rata turnover 20D; tetap proses ticker dengan data cukup.
                liquidity = []
                for ticker, frame in daily_map.items():
                    turnover20 = safe_float((frame.Close * frame.Volume).tail(20).mean(), 0)
                    liquidity.append((ticker, turnover20))
                liquidity.sort(key=lambda z: z[1], reverse=True)
                shortlist = [t for t, _ in liquidity[:int(max_scan)]]
                status.write(f"2/3 • Menganalisis tren harian/mingguan dan akumulasi proxy pada {len(shortlist)} ticker paling likuid...")
                results = []
                for i, ticker in enumerate(shortlist):
                    try:
                        row = analyze_swing(ticker, daily_map[ticker], capital, risk_pct, min_turnover, owned, holding_days)
                        if row:
                            results.append(row)
                            diag.append({"Ticker":ticker,"Status":"DIPROSES","Baris harian":len(daily_map[ticker]),"Detail":row["Sinyal"]})
                        else:
                            diag.append({"Ticker":ticker,"Status":"ANALISIS GAGAL","Baris harian":len(daily_map[ticker]),"Detail":"Data indikator tidak memadai"})
                    except Exception as exc:
                        diag.append({"Ticker":ticker,"Status":"ERROR ANALISIS","Baris harian":len(daily_map[ticker]),"Detail":f"{type(exc).__name__}: {exc}"[:200]})
                    progress.progress(0.55 + 0.45*(i+1)/max(1,len(shortlist)))
                if results:
                    out = pd.DataFrame(results)
                    priority = {"BUY":0,"EARLY BUY":1,"SELL / EXIT":2,"WATCH / WAIT":3,"NO TRADE":4}
                    out["_p"] = out.Sinyal.map(priority).fillna(9)
                    out = out.sort_values(["_p","Skor","Avg nilai transaksi 20D (Rp)"], ascending=[True,False,False]).drop(columns="_p")
                    st.session_state["swing_results"] = out
                    st.session_state["swing_time"] = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S WIB")
                    st.session_state["swing_source"] = source_name
                    st.session_state["swing_diag"] = pd.DataFrame(diag)
                    st.success(f"Scan selesai: {len(out)} saham dianalisis dari {len(tickers)} ticker universe; shortlist {len(shortlist)} ticker.")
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
    st.subheader("🏆 Ranking kandidat swing")
    st.caption(f"Waktu scan: {st.session_state.get('swing_time','-')} • Sumber: {st.session_state.get('swing_source','-')} • Horizon 7–30 hari bursa • Likuiditas berdasarkan rata-rata turnover 20 hari")
    a,b,c,d = st.columns(4)
    a.metric("BUY", int((df.Sinyal=="BUY").sum()))
    b.metric("EARLY BUY", int((df.Sinyal=="EARLY BUY").sum()))
    c.metric("SELL / EXIT", int((df.Sinyal=="SELL / EXIT").sum()))
    d.metric("WATCH / NO TRADE", int(df.Sinyal.isin(["WATCH / WAIT","NO TRADE"]).sum()))
    st.markdown("#### ⭐ Top 10 kandidat hasil ranking")
    show_cols = ["Kode","Harga terakhir","Sinyal","Skor","Horizon target (hari bursa)","Hari dimiliki (input)","Avg nilai transaksi 20D (Rp)","Tren harian","Tren mingguan","RSI14","Volume / avg20","Status akumulasi","Setup","Entry indikatif","Stop loss","TP1 (1.5R)","TP2 (2.5R)","TP3 (3R)","Lot estimasi","Risiko estimasi (Rp)"]
    st.dataframe(df.head(10)[show_cols], use_container_width=True, hide_index=True,
        column_config={"Harga terakhir":st.column_config.NumberColumn(format="Rp %.2f"),"Avg nilai transaksi 20D (Rp)":st.column_config.NumberColumn(format="Rp %.0f"),"RSI14":st.column_config.NumberColumn(format="%.1f"),"Volume / avg20":st.column_config.NumberColumn(format="%.2fx"),"Entry indikatif":st.column_config.NumberColumn(format="Rp %.2f"),"Stop loss":st.column_config.NumberColumn(format="Rp %.2f"),"TP1 (1.5R)":st.column_config.NumberColumn(format="Rp %.2f"),"TP2 (2.5R)":st.column_config.NumberColumn(format="Rp %.2f"),"TP3 (3R)":st.column_config.NumberColumn(format="Rp %.2f")})
    st.markdown("#### Seluruh hasil analisis")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download hasil scan swing CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_scan_swing.csv", mime="text/csv")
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
        st.write(f"**Estimasi {int(row['Lot estimasi']):,} lot** • Nilai posisi Rp{row['Nilai posisi (Rp)']:,.0f} • Risiko estimasi Rp{row['Risiko estimasi (Rp)']:,.0f}")
        st.write(f"**Setup:** {row['Setup']} • **Akumulasi:** {row['Status akumulasi']} • **Catatan:** {row['Catatan']}")
    st.caption("BUY adalah kandidat entry setelah konfirmasi. EARLY BUY adalah watchlist setup awal, bukan perintah beli. Target holding 7–30 hari bursa; evaluasi ulang jika setup gagal dan jangan menunggu 7 hari bila stop loss tersentuh. TP bertahap dan SL adalah estimasi teknikal; sesuaikan dengan harga eksekusi dan biaya broker.")

st.divider()
st.caption(f"GOLDEN SMART MONEY AI v3.1 SWING 7–30 HARI • Risiko default 1% dari modal Rp10 juta = Rp100.000/transaksi. Analisis harian + mingguan untuk horizon 7–30 hari bursa. Data OHLCV tidak membuktikan broker flow.")
st.subheader("📒 Trading Journal")
journal = pd.DataFrame(columns=["Tanggal","Kode","Arah","Entry aktual","Exit aktual","Lot","Stop loss rencana","TP rencana","Biaya broker","P/L bersih","Catatan"])
st.download_button("⬇️ Download template Trading Journal", journal.to_csv(index=False).encode("utf-8-sig"), file_name="golden_smart_money_swing_journal.csv", mime="text/csv")
