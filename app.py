import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="Stocks Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 12% 0%, #0d223e 0%, #071222 50%, #040912 100%);
            color: #eaf2fb;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #09182c 0%, #06101e 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }
        .top-header {
            background: linear-gradient(120deg, rgba(16, 40, 72, 0.94), rgba(9, 24, 45, 0.96));
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 16px;
            padding: 14px 18px;
            margin-bottom: 14px;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }
        .top-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .status-chip {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 4px 11px;
            border-radius: 999px;
        }
        .status-open {
            background: rgba(16, 185, 129, 0.18);
            color: #6ee7b7;
            border: 1px solid rgba(52, 211, 153, 0.45);
        }
        .status-closed {
            background: rgba(148, 163, 184, 0.16);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.35);
        }
        .home-stock-card-gain {
            background: linear-gradient(145deg, rgba(13, 42, 62, 0.95), rgba(8, 28, 42, 0.98));
            border: 1px solid rgba(52, 211, 153, 0.42);
            border-left: 5px solid #10b981;
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 10px;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32);
        }
        .home-stock-card-loss {
            background: linear-gradient(145deg, rgba(38, 22, 46, 0.95), rgba(14, 22, 40, 0.98));
            border: 1px solid rgba(251, 113, 133, 0.42);
            border-left: 5px solid #f43f5e;
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 10px;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32);
        }
        .home-card-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 10px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .home-card-bottom {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 10px;
        }
        .home-card-price {
            font-size: 1.48rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: -0.01em;
        }
        .home-badge-gain {
            background: rgba(16, 185, 129, 0.20);
            color: #34d399;
            border: 1px solid rgba(52, 211, 153, 0.45);
            font-size: 0.92rem;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
        }
        .home-badge-loss {
            background: rgba(244, 63, 94, 0.20);
            color: #fb7185;
            border: 1px solid rgba(251, 113, 133, 0.45);
            font-size: 0.92rem;
            font-weight: 700;
            padding: 4px 12px;
            border-radius: 999px;
        }
        .pill-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #bae6fd;
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.76rem;
            margin: 2px 6px 2px 0;
        }
        .fx-card-local {
            background: rgba(15, 35, 62, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 12px;
            padding: 12px 15px;
            margin-bottom: 10px;
        }
        .fx-card-inr {
            background: linear-gradient(120deg, rgba(16, 65, 58, 0.78), rgba(11, 38, 56, 0.92));
            border: 1px solid rgba(52, 211, 153, 0.45);
            border-radius: 12px;
            padding: 12px 15px;
            margin-bottom: 10px;
        }
        .fx-label {
            font-size: 0.78rem;
            color: #93c5fd;
            margin-bottom: 3px;
        }
        .fx-label-inr {
            font-size: 0.78rem;
            color: #6ee7b7;
            margin-bottom: 3px;
        }
        .fx-value {
            font-size: 1.32rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .fx-sub {
            font-size: 0.75rem;
            color: #cbd5e1;
            margin-top: 2px;
        }
        .line-stock-row {
            background: rgba(13, 31, 56, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 12px;
            padding: 11px 14px;
            margin-bottom: 8px;
        }
        .article-box {
            background: linear-gradient(145deg, rgba(12, 29, 54, 0.96), rgba(7, 19, 36, 0.98));
            border: 1px solid rgba(56, 189, 248, 0.26);
            border-radius: 14px;
            padding: 16px 18px;
            margin-top: 6px;
            line-height: 1.65;
        }
        .article-headline {
            font-size: 1.1rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 10px;
        }
        .article-section-title {
            font-size: 0.84rem;
            font-weight: 700;
            color: #38bdf8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin: 12px 0 4px 0;
        }
        .article-text {
            font-size: 0.93rem;
            color: #e2e8f0;
            margin-bottom: 8px;
        }
        .article-source-footer {
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px solid rgba(148, 163, 184, 0.2);
            font-size: 0.84rem;
            color: #93c5fd;
        }
        [data-testid="stMetric"] {
            background: rgba(15, 35, 62, 0.82);
            border: 1px solid rgba(125, 211, 252, 0.16);
            border-radius: 12px;
            padding: 10px 12px;
        }
        div[data-testid="stSidebar"] button[kind="secondary"] {
            padding: 0.22rem 0.55rem;
            font-size: 0.76rem;
            border-radius: 8px;
            border: 1px solid rgba(56, 189, 248, 0.28);
            background: rgba(16, 40, 72, 0.75);
            color: #bae6fd;
            text-align: left;
            justify-content: flex-start;
        }
        @media (max-width: 768px) {
            .top-title {
                font-size: 1.24rem;
            }
            .home-card-price {
                font-size: 1.25rem;
            }
            .home-stock-card-gain, .home-stock-card-loss {
                padding: 14px 15px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


CURRENCY_SYMBOLS = {
    "INR": "₹",
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
    "CNY": "¥",
    "HKD": "HK$",
    "SGD": "S$",
    "AUD": "A$",
    "CAD": "C$",
    "CHF": "CHF ",
    "KRW": "₩",
}

FALLBACK_INR_RATES = {
    "INR": 1.0,
    "USD": 85.0,
    "EUR": 92.0,
    "GBP": 108.0,
    "JPY": 0.57,
    "CNY": 11.8,
    "HKD": 10.9,
    "SGD": 63.5,
    "AUD": 55.5,
    "CAD": 61.0,
    "CHF": 96.0,
    "KRW": 0.062,
}

SUFFIX_COUNTRY_FLAGS = {
    ".NS": ("🇮🇳", "India"),
    ".BO": ("🇮🇳", "India"),
    ".L": ("🇬🇧", "UK"),
    ".TO": ("🇨🇦", "Canada"),
    ".V": ("🇨🇦", "Canada"),
    ".HK": ("🇭🇰", "Hong Kong"),
    ".T": ("🇯🇵", "Japan"),
    ".DE": ("🇩🇪", "Germany"),
    ".F": ("🇩🇪", "Germany"),
    ".PA": ("🇫🇷", "France"),
    ".AX": ("🇦🇺", "Australia"),
    ".SI": ("🇸🇬", "Singapore"),
    ".KS": ("🇰🇷", "South Korea"),
    ".KQ": ("🇰🇷", "South Korea"),
    ".SS": ("🇨🇳", "China"),
    ".SZ": ("🇨🇳", "China"),
    ".TW": ("🇹🇼", "Taiwan"),
    ".SW": ("🇨🇭", "Switzerland"),
    ".AS": ("🇳🇱", "Netherlands"),
    ".MC": ("🇪🇸", "Spain"),
    ".MI": ("🇮🇹", "Italy"),
    ".SA": ("🇧🇷", "Brazil"),
}

EXCHANGE_COUNTRY_FLAGS = {
    "NSE": ("🇮🇳", "India"),
    "BSE": ("🇮🇳", "India"),
    "NSI": ("🇮🇳", "India"),
    "BOM": ("🇮🇳", "India"),
    "NASDAQ": ("🇺🇸", "USA"),
    "NYSE": ("🇺🇸", "USA"),
    "NMS": ("🇺🇸", "USA"),
    "NYQ": ("🇺🇸", "USA"),
    "NGM": ("🇺🇸", "USA"),
    "NCM": ("🇺🇸", "USA"),
    "PCX": ("🇺🇸", "USA"),
    "LSE": ("🇬🇧", "UK"),
    "TSX": ("🇨🇦", "Canada"),
    "HKSE": ("🇭🇰", "Hong Kong"),
    "HKG": ("🇭🇰", "Hong Kong"),
    "TYO": ("🇯🇵", "Japan"),
    "JPX": ("🇯🇵", "Japan"),
    "FRA": ("🇩🇪", "Germany"),
    "XETRA": ("🇩🇪", "Germany"),
    "PAR": ("🇫🇷", "France"),
    "ASX": ("🇦🇺", "Australia"),
    "SGX": ("🇸🇬", "Singapore"),
    "KRX": ("🇰🇷", "South Korea"),
    "SHH": ("🇨🇳", "China"),
    "SHZ": ("🇨🇳", "China"),
}

CURRENCY_COUNTRY_FLAGS = {
    "INR": ("🇮🇳", "India"),
    "USD": ("🇺🇸", "USA"),
    "GBP": ("🇬🇧", "UK"),
    "CAD": ("🇨🇦", "Canada"),
    "HKD": ("🇭🇰", "Hong Kong"),
    "JPY": ("🇯🇵", "Japan"),
    "AUD": ("🇦🇺", "Australia"),
    "SGD": ("🇸🇬", "Singapore"),
    "KRW": ("🇰🇷", "South Korea"),
    "CNY": ("🇨🇳", "China"),
    "CHF": ("🇨🇭", "Switzerland"),
    "EUR": ("🇪🇺", "Europe"),
}


def is_indian_market_open_now() -> bool:
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    if now_ist.weekday() >= 5:
        return False
    current_t = now_ist.time()
    return time(9, 15) <= current_t <= time(15, 30)


def get_country_flag_badge(symbol: str = "", exchange: str = "", currency: str = "") -> str:
    sym = (symbol or "").upper().strip()
    exch = (exchange or "").upper().strip()
    curr = (currency or "").upper().strip()

    for suffix, (flag, country) in SUFFIX_COUNTRY_FLAGS.items():
        if sym.endswith(suffix):
            return f"{flag} {country}"

    if exch in EXCHANGE_COUNTRY_FLAGS:
        flag, country = EXCHANGE_COUNTRY_FLAGS[exch]
        return f"{flag} {country}"

    for key, (flag, country) in EXCHANGE_COUNTRY_FLAGS.items():
        if key and key in exch:
            return f"{flag} {country}"

    if curr in CURRENCY_COUNTRY_FLAGS:
        flag, country = CURRENCY_COUNTRY_FLAGS[curr]
        return f"{flag} {country}"

    if sym and "." not in sym and "^" not in sym and "-" not in sym:
        return "🇺🇸 USA"

    return "🌐 Global"


def get_currency_symbol(currency_code: str, ticker_symbol: str = "") -> str:
    code = (currency_code or "").upper().strip()
    if code in CURRENCY_SYMBOLS:
        return CURRENCY_SYMBOLS[code]
    t = ticker_symbol.upper()
    if t.endswith(".NS") or t.endswith(".BO"):
        return "₹"
    return f"{code} " if code else "$"


@st.cache_data(ttl=1800, show_spinner=False)
def get_inr_exchange_rate(currency_code: str) -> float:
    code = (currency_code or "USD").upper().strip()
    if code == "INR":
        return 1.0
    try:
        fx = yf.Ticker(f"{code}INR=X")
        hist = fx.history(period="5d")
        if not hist.empty:
            rate = float(hist["Close"].dropna().iloc[-1])
            if rate > 0:
                return round(rate, 4)
    except Exception:
        pass
    return FALLBACK_INR_RATES.get(code, 85.0)


@st.cache_data(ttl=60, show_spinner=False)
def fetch_index_overview(symbol: str, label: str, fallback_price: float, fallback_pct: float) -> dict:
    try:
        t = yf.Ticker(symbol)
        hist = t.history(period="5d")
        if not hist.empty and len(hist["Close"].dropna()) >= 1:
            closes = hist["Close"].dropna()
            last_p = float(closes.iloc[-1])
            prev_p = float(closes.iloc[-2]) if len(closes) >= 2 else float(t.info.get("previousClose") or last_p)
            chg_pct = ((last_p - prev_p) / prev_p * 100.0) if prev_p else 0.0
            df_clean = hist[["Open", "High", "Low", "Close", "Volume"]].reset_index()
            df_clean["Date"] = pd.to_datetime(df_clean["Date"]).dt.tz_localize(None)
            return {
                "symbol": symbol,
                "label": label,
                "price": last_p,
                "pct": chg_pct,
                "df": df_clean,
            }
    except Exception:
        pass
    return {
        "symbol": symbol,
        "label": label,
        "price": fallback_price,
        "pct": fallback_pct,
        "df": None,
    }


@st.cache_data(ttl=900, show_spinner=False)
def search_global_stocks_online(query: str, limit: int = 4) -> list[dict]:
    q = query.strip()
    if not q:
        defaults = [
            {"symbol": "BPCL.NS", "name": "Bharat Petroleum", "exchange": "NSE"},
            {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "exchange": "NSE"},
            {"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ"},
            {"symbol": "AMZN", "name": "Amazon.com Inc.", "exchange": "NASDAQ"},
        ]
        for d in defaults:
            d["flag_badge"] = get_country_flag_badge(d["symbol"], d["exchange"], "")
        return defaults[:limit]

    keyword_hints = {
        "AWS": "AMZN",
        "AMAZON": "AMZN",
        "GOOGLE": "GOOGL",
        "FACEBOOK": "META",
        "TATA": "TCS.NS",
        "BPCL": "BPCL.NS",
    }
    search_q = keyword_hints.get(q.upper(), q)
    results = []
    seen = set()

    for host in ("https://query2.finance.yahoo.com", "https://query1.finance.yahoo.com"):
        try:
            encoded = urllib.parse.quote(search_q)
            url = f"{host}/v1/finance/search?q={encoded}&quotesCount=10&newsCount=0&listsCount=0"
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("quotes", []):
                qtype = str(item.get("quoteType", "")).upper()
                if qtype and qtype not in {"EQUITY", "ETF", "INDEX"}:
                    continue
                sym = str(item.get("symbol", "")).strip().upper()
                name = str(item.get("shortname") or item.get("longname") or sym).strip()
                exch = str(item.get("exchDisp") or item.get("exchange") or "").strip()
                if sym and sym not in seen:
                    seen.add(sym)
                    results.append({
                        "symbol": sym,
                        "name": name,
                        "exchange": exch,
                        "flag_badge": get_country_flag_badge(sym, exch, ""),
                    })
                    if len(results) >= limit:
                        return results
        except Exception:
            continue

    try:
        s_obj = yf.Search(search_q, max_results=8, news_count=0, enable_fuzzy_query=True)
        for item in getattr(s_obj, "quotes", []) or []:
            sym = str(item.get("symbol", "")).strip().upper()
            name = str(item.get("shortname") or item.get("longname") or sym).strip()
            exch = str(item.get("exchDisp") or item.get("exchange") or "").strip()
            if sym and sym not in seen:
                seen.add(sym)
                results.append({
                    "symbol": sym,
                    "name": name,
                    "exchange": exch,
                    "flag_badge": get_country_flag_badge(sym, exch, ""),
                })
                if len(results) >= limit:
                    return results
    except Exception:
        pass

    return results


def resolve_online_ticker(raw_input: str) -> str:
    text = raw_input.strip()
    if not text:
        return ""
    upper = text.upper()

    if "." in upper or "^" in upper or "-" in upper:
        return upper

    matches = search_global_stocks_online(text, limit=6)
    if matches:
        for m in matches:
            if m["symbol"] == upper:
                return m["symbol"]
        for m in matches:
            if m["symbol"] == f"{upper}.NS":
                return m["symbol"]
        return matches[0]["symbol"]

    return upper


def format_compact_money(val, sym: str, scale_div: float, suffix: str) -> str:
    if val is None or not isinstance(val, (int, float)) or np.isnan(val):
        return "N/A"
    return f"{sym}{val / scale_div:,.2f} {suffix}".strip()


@st.cache_data(ttl=120 if is_indian_market_open_now() else 900, show_spinner=False)
def fetch_price_and_fundamentals(ticker_symbol: str, period: str = "5y"):
    stock = yf.Ticker(ticker_symbol)
    interval = "5m" if (period == "5y" and is_indian_market_open_now() and ticker_symbol.endswith((".NS", ".BO"))) else "1d"
    price_df = stock.history(period="5d" if interval == "5m" else period, interval=interval)
    if price_df.empty:
        price_df = stock.history(period=period)
    if price_df.empty:
        return None, {}, "$", "USD", 85.0, 0.0

    price_df = price_df[["Open", "High", "Low", "Close", "Volume"]].reset_index()
    date_col = "Datetime" if "Datetime" in price_df.columns else "Date"
    price_df["Date"] = pd.to_datetime(price_df[date_col]).dt.tz_localize(None)

    info = {}
    try:
        info = stock.info or {}
    except Exception:
        info = {}

    curr_code = str(info.get("currency") or ("INR" if ticker_symbol.endswith((".NS", ".BO")) else "USD")).upper().strip()
    curr_sym = get_currency_symbol(curr_code, ticker_symbol)
    inr_rate = get_inr_exchange_rate(curr_code)
    exch_str = str(info.get("exchange") or "")
    country_flag = get_country_flag_badge(ticker_symbol, exch_str, curr_code)

    closes = price_df["Close"].dropna()
    latest_px = float(info.get("currentPrice") or closes.iloc[-1])
    prev_px = float(info.get("previousClose") or (closes.iloc[-2] if len(closes) >= 2 else latest_px))
    day_pct = ((latest_px - prev_px) / prev_px * 100.0) if prev_px else 0.0

    daily_ret = closes.pct_change().dropna()
    ann_volatility_pct = round(float(daily_ret.std() * np.sqrt(252) * 100), 2) if len(daily_ret) > 5 else None

    debt_to_equity_raw = info.get("debtToEquity")
    op_margin_raw = info.get("operatingMargins")
    roe_raw = info.get("returnOnEquity")
    promoter_raw = info.get("heldPercentInsiders")
    pe_raw = info.get("trailingPE")
    revenue_raw = info.get("totalRevenue")
    net_profit_raw = info.get("netIncomeToCommon")
    shares_raw = info.get("sharesOutstanding")
    float_shares_raw = info.get("floatShares")

    scale_div = 1e7 if curr_sym == "₹" else 1e6
    unit_suffix = "Cr" if curr_sym == "₹" else "M"
    density_pct = (
        round((float_shares_raw / shares_raw) * 100, 1)
        if (isinstance(float_shares_raw, (int, float)) and isinstance(shares_raw, (int, float)) and shares_raw > 0)
        else (round(shares_raw / 1e7, 2) if isinstance(shares_raw, (int, float)) and shares_raw > 0 else "N/A")
    )
    density_label = "Free-Float Density (%)" if isinstance(float_shares_raw, (int, float)) and isinstance(shares_raw, (int, float)) else "Share Supply (Cr)"

    fundamentals = {
        "Company Name": info.get("longName") or info.get("shortName") or ticker_symbol,
        "Country": country_flag,
        "Exchange": exch_str or "Global",
        "Price": f"{curr_sym}{latest_px:,.2f}",
        "P/E Ratio": round(pe_raw, 2) if pe_raw else "N/A",
        "ROE (%)": f"{round(roe_raw * 100, 2)}%" if roe_raw is not None else "N/A",
        density_label: f"{density_pct}%" if isinstance(density_pct, float) and density_label.endswith("(%)") else str(density_pct),
        f"Revenue ({unit_suffix})": format_compact_money(revenue_raw, curr_sym, scale_div, unit_suffix),
        f"Net Profit ({unit_suffix})": format_compact_money(net_profit_raw, curr_sym, scale_div, unit_suffix),
        "Operating Margin (%)": f"{round(op_margin_raw * 100, 2)}%" if op_margin_raw is not None else "N/A",
        "Debt to Equity": round(debt_to_equity_raw / 100, 2) if debt_to_equity_raw is not None else "N/A",
        "Promoter / Insider (%)": f"{round(promoter_raw * 100, 2)}%" if promoter_raw is not None else "N/A",
        "Volatility (%)": f"{ann_volatility_pct:.2f}%" if ann_volatility_pct is not None else "N/A",
    }
    return price_df, fundamentals, curr_sym, curr_code, inr_rate, round(day_pct, 2)


@st.cache_data(ttl=900, show_spinner=False)
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["SMA_20"] = out["Close"].rolling(window=20).mean()
    out["SMA_50"] = out["Close"].rolling(window=50).mean()
    out["SMA_200"] = out["Close"].rolling(window=200).mean()

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-10)
    out["RSI_14"] = 100 - (100 / (1 + rs))

    ema_12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = out["Close"].ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    out["Vol_Avg_20"] = out["Volume"].rolling(window=20).mean()
    return out


def clean_html_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    no_tags = re.sub(r"<[^>]+>", " ", raw_html)
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


def build_news_visual_svg(ticker: str, company_name: str, label: str, source: str) -> str:
    if label == "Positive":
        accent = "#10b981"
        glow = "#34d399"
        trend_path = "M40,135 L130,115 L220,122 L320,82 L420,90 L520,45 L620,32"
        badge_txt = "POSITIVE / BULLISH SIGNAL"
    elif label == "Negative":
        accent = "#f43f5e"
        glow = "#fb7185"
        trend_path = "M40,40 L130,55 L220,48 L320,88 L420,95 L520,125 L620,140"
        badge_txt = "NEGATIVE / CAUTION SIGNAL"
    else:
        accent = "#38bdf8"
        glow = "#7dd3fc"
        trend_path = "M40,95 L130,85 L220,102 L320,88 L420,94 L520,82 L620,86"
        badge_txt = "NEUTRAL / MARKET UPDATE"

    safe_company = html.escape(company_name[:34])
    safe_ticker = html.escape(ticker[:14])
    safe_source = html.escape(source[:26])

    return f"""
    <svg viewBox="0 0 660 175" width="100%" xmlns="http://www.w3.org/2000/svg"
         style="border-radius:12px; border:1px solid rgba(56,189,248,0.28); margin-bottom:10px; display:block;">
      <defs>
        <linearGradient id="bgGrad_{safe_ticker}" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#0b1f3a"/>
          <stop offset="100%" stop-color="#051020"/>
        </linearGradient>
      </defs>
      <rect width="660" height="175" fill="url(#bgGrad_{safe_ticker})"/>
      <g stroke="rgba(148,163,184,0.10)" stroke-width="1">
        <line x1="0" y1="45" x2="660" y2="45"/>
        <line x1="0" y1="90" x2="660" y2="90"/>
        <line x1="0" y1="135" x2="660" y2="135"/>
        <line x1="165" y1="0" x2="165" y2="175"/>
        <line x1="330" y1="0" x2="330" y2="175"/>
        <line x1="495" y1="0" x2="495" y2="175"/>
      </g>
      <path d="{trend_path}" fill="none" stroke="{glow}" stroke-width="3.5" stroke-linecap="round"/>
      <rect x="24" y="20" width="210" height="24" rx="12" fill="{accent}" fill-opacity="0.22" stroke="{accent}"/>
      <text x="36" y="36" fill="#f8fafc" font-family="sans-serif" font-size="11" font-weight="bold">{badge_txt}</text>
      <text x="24" y="76" fill="#f8fafc" font-family="sans-serif" font-size="22" font-weight="bold">{safe_ticker}</text>
      <text x="24" y="102" fill="#bae6fd" font-family="sans-serif" font-size="14">{safe_company}</text>
      <text x="24" y="152" fill="#94a3b8" font-family="sans-serif" font-size="12">Market News Visual • Publisher: {safe_source}</text>
    </svg>
    """


def generate_hinglish_article_summary(
    clean_title: str,
    raw_summary: str,
    ticker: str,
    company_name: str,
    label: str,
    source: str,
) -> dict:
    lower = f"{clean_title} {raw_summary}".lower()
    if any(k in lower for k in ["earning", "quarter", "q1", "q2", "q3", "q4", "profit", "revenue", "results", "margin"]):
        topic = "Company ke Quarterly Results aur Earnings"
        topic_detail = (
            f"Yeh khabar **{company_name} ({ticker})** ke financial performance, revenue growth ya profit margins se judi hai. "
            "Jab kisi company ke earnings ya sales expectations se behtar rehte hain, toh institutional aur retail investors ka bharosa badhta hai; "
            "wahin agar margins ya revenue mein kami aati hai toh short-term pressure dekhne ko mil sakta hai."
        )
    elif any(k in lower for k in ["deal", "order", "contract", "partnership", "ai", "launch", "product", "expansion"]):
        topic = "Naya Business Deal, Product Launch ya Expansion"
        topic_detail = (
            f"Is update mein **{company_name} ({ticker})** ke naye business deal, technology/AI launch ya market expansion ki baat ki gayi hai. "
            "Aise strategic steps aane wale quarters mein company ki revenue pipeline ko majboot kar sakte hain."
        )
    elif any(k in lower for k in ["buy", "upgrade", "target", "rating", "rally", "surge", "gain", "high"]):
        topic = "Market Momentum aur Analyst View"
        topic_detail = (
            f"**{company_name} ({ticker})** ke share price momentum ya brokerage/analyst outlook ko lekar market mein positive activity dikh rahi hai. "
            "Investors is baat par nazar rakhte hain ki volume ke saath yeh trend kitna sustain karta hai."
        )
    elif any(k in lower for k in ["drop", "fall", "slump", "cut", "downgrade", "probe", "lawsuit", "penalty", "layoff", "debt"]):
        topic = "Market Risk, Price Correction ya Regulatory Update"
        topic_detail = (
            f"Is news mein **{company_name} ({ticker})** ke liye kisi short-term challenge, price correction, ya regulatory/cost pressure ka zikr hai. "
            "Aisi khabron ke baad market mein volatility badh sakti hai, isliye risk management aur support levels dekhna zaroori hota hai."
        )
    else:
        topic = "Global Market aur Stock Update"
        topic_detail = (
            f"Yeh report **{company_name} ({ticker})** ke current market sentiment aur sector trends par light daalti hai. "
            "Global market cues aur sector movement ka seedha asar stock ki short-to-medium term direction par padta hai."
        )

    if label == "Positive":
        impact_line = (
            f"**Stock Impact (Positive Tilt):** Headline ke keywords ke hisaab se yeh khabar **{ticker}** ke liye positive sentiment dikha rahi hai. "
            "Agar overall market trend bhi support kare, toh buyers ki interest badh sakti hai."
        )
    elif label == "Negative":
        impact_line = (
            f"**Stock Impact (Caution / Negative Tilt):** Is khabar ka tone thoda cautious/negative hai, jisse **{ticker}** mein short-term profit booking ya pressure aa sakta hai."
        )
    else:
        impact_line = (
            f"**Stock Impact (Neutral / Informational):** Yeh ek informational update hai — iska asar aane wale price action aur volume confirmation par depend karega."
        )

    snippet_clean = raw_summary[:260].strip()
    if snippet_clean and snippet_clean.lower() not in clean_title.lower():
        report_brief = f"Report ke mukhya points: \"{snippet_clean}...\""
    else:
        report_brief = f"Headline highlight: \"{clean_title}\""

    return {
        "topic": topic,
        "report_brief": report_brief,
        "topic_detail": topic_detail,
        "impact_line": impact_line,
        "source": source,
    }


@st.cache_data(ttl=900, show_spinner=False)
def fetch_and_score_news(stock_name: str, company_name: str = "", ticker_full: str = "", max_items: int = 5) -> dict:
    positive_words = {
        "surge", "surges", "jump", "jumps", "rally", "rallies", "gain", "gains",
        "profit", "beat", "beats", "growth", "deal", "order", "win", "wins",
        "upgrade", "upgrades", "buy", "bullish", "high", "strong", "boost",
        "dividend", "expansion", "rise", "rises", "record", "partnership", "launch",
    }
    negative_words = {
        "fall", "falls", "drop", "drops", "slump", "loss", "losses", "miss",
        "misses", "decline", "cut", "cuts", "downgrade", "downgrades", "sell",
        "bearish", "low", "weak", "crash", "penalty", "probe", "layoff",
        "layoffs", "plunge", "risk", "warning", "debt", "lawsuit", "delay",
    }

    search_term = company_name.strip() if company_name and company_name.upper() != stock_name.upper() else stock_name
    articles = []
    seen_titles = set()

    def parse_rss_url(rss_url: str):
        try:
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as response:
                xml_data = response.read()
            root = ET.fromstring(xml_data)
            for item in root.findall(".//item"):
                raw_title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                desc_raw = item.findtext("description") or ""
                source_el = item.find("source")
                source = (
                    source_el.text.strip()
                    if source_el is not None and source_el.text
                    else "Global Finance"
                )
                clean_title = raw_title
                if " - " in raw_title and source != "Global Finance":
                    parts = raw_title.rsplit(" - ", 1)
                    if len(parts[0]) > 15:
                        clean_title = parts[0].strip()

                norm_title = clean_title.lower()
                if clean_title and norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    articles.append({
                        "title": clean_title,
                        "source": source,
                        "link": link,
                        "summary": clean_html_text(desc_raw),
                    })
                    if len(articles) >= max_items:
                        break
        except Exception:
            pass

    global_query = urllib.parse.quote(
        f'({stock_name} OR "{search_term}") (stock OR shares OR earnings OR market) '
        f'(site:reuters.com OR site:cnbc.com OR site:marketwatch.com OR site:finance.yahoo.com) when:7d'
    )
    parse_rss_url(
        f"https://news.google.com/rss/search?q={global_query}&hl=en-US&gl=US&ceid=US:en"
    )

    if len(articles) < max_items:
        broad_query = urllib.parse.quote(f"{stock_name} {search_term} stock market news when:7d")
        parse_rss_url(
            f"https://news.google.com/rss/search?q={broad_query}&hl=en-US&gl=US&ceid=US:en"
        )

    if len(articles) < max_items:
        yahoo_ticker = urllib.parse.quote((ticker_full or stock_name).strip().upper())
        parse_rss_url(
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={yahoo_ticker}&region=US&lang=en-US"
        )

    scored = []
    total = 0.0
    for a in articles[:max_items]:
        words = set(w.strip(".,:;!?()[]'\"-%$₹€£¥").lower() for w in a["title"].split())
        pos_hits = len(words & positive_words)
        neg_hits = len(words & negative_words)
        if pos_hits > neg_hits:
            score, label = min(1.0, 0.35 * (pos_hits - neg_hits)), "Positive"
        elif neg_hits > pos_hits:
            score, label = max(-1.0, -0.35 * (neg_hits - pos_hits)), "Negative"
        else:
            score, label = 0.0, "Neutral"
        total += score
        scored.append({
            "title": a["title"],
            "source": a["source"],
            "link": a["link"],
            "summary": a["summary"],
            "score": round(score, 2),
            "label": label,
        })

    avg_score = round(total / len(scored), 2) if scored else 0.0
    overall = (
        "Bullish" if avg_score >= 0.15
        else ("Bearish" if avg_score <= -0.15 else "Neutral")
    )
    return {
        "overall_sentiment": overall,
        "sentiment_score": avg_score,
        "headline_scores": scored,
    }


@st.cache_data(ttl=900, show_spinner=False)
def cached_horizon_estimate_v2(
    ticker: str,
    period: str,
    close_values: tuple,
    high_values: tuple,
    low_values: tuple,
    open_values: tuple,
    vol_values: tuple,
    horizon_days: int,
    news_score: float,
) -> dict:
    df = pd.DataFrame({
        "Open": open_values,
        "High": high_values,
        "Low": low_values,
        "Close": close_values,
        "Volume": vol_values,
    })
    df = add_technical_indicators(df)

    feat = df.copy()
    feat["Return_1d"] = feat["Close"].pct_change()
    feat["Return_5d"] = feat["Close"].pct_change(5)
    feat["Return_10d"] = feat["Close"].pct_change(10)
    feat["Volatility_10d"] = feat["Return_1d"].rolling(10).std()
    feat["Dist_SMA20"] = (feat["Close"] - feat["SMA_20"]) / feat["SMA_20"]
    feat["Dist_SMA50"] = (feat["Close"] - feat["SMA_50"]) / feat["SMA_50"]
    feat["Dist_SMA200"] = (feat["Close"] - feat["SMA_200"]) / feat["SMA_200"]
    feat["SMA50_vs_SMA200"] = (feat["SMA_50"] - feat["SMA_200"]) / feat["SMA_200"]
    feat["MACD_Diff"] = feat["MACD"] - feat["MACD_Signal"]
    feat["Vol_Ratio_20"] = feat["Volume"] / feat["Vol_Avg_20"].replace(0, np.nan)
    feat["Future_Ret"] = feat["Close"].shift(-horizon_days) / feat["Close"] - 1.0
    feat["Target_Up"] = (feat["Future_Ret"] > 0).astype(int)

    feature_cols = [
        "Return_1d", "Return_5d", "Return_10d", "Volatility_10d",
        "Dist_SMA20", "Dist_SMA50", "Dist_SMA200", "SMA50_vs_SMA200",
        "RSI_14", "MACD_Diff", "Vol_Ratio_20",
    ]

    latest_row = feat.dropna(subset=feature_cols).iloc[[-1]].copy()
    valid_df = feat.dropna(subset=feature_cols + ["Target_Up", "Future_Ret"]).copy()

    latest_close = float(latest_row["Close"].iloc[0])
    latest_sma50 = float(latest_row["SMA_50"].iloc[0]) if pd.notna(latest_row["SMA_50"].iloc[0]) else latest_close
    latest_rsi = float(latest_row["RSI_14"].iloc[0])

    if len(valid_df) < 80:
        hist_rets = feat["Future_Ret"].dropna()
        win_rate = float((hist_rets > 0).mean() * 100) if len(hist_rets) > 0 else 50.0
        profit_chance = max(5.0, min(95.0, win_rate + news_score * 2.0))
        return {
            "profit_chance": profit_chance,
            "loss_chance": 100.0 - profit_chance,
            "avg_ret": float(hist_rets.mean() * 100) if len(hist_rets) > 0 else 0.0,
            "p10_ret": float(np.percentile(hist_rets, 10) * 100) if len(hist_rets) > 0 else 0.0,
            "p90_ret": float(np.percentile(hist_rets, 90) * 100) if len(hist_rets) > 0 else 0.0,
            "latest_close": latest_close,
            "latest_sma50": latest_sma50,
            "latest_rsi": latest_rsi,
        }

    split_idx = int(len(valid_df) * 0.8)
    X_train, y_train = valid_df[feature_cols].iloc[:split_idx], valid_df["Target_Up"].iloc[:split_idx]

    model = RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    model.fit(valid_df[feature_cols], valid_df["Target_Up"])
    ml_up = float(model.predict_proba(latest_row[feature_cols])[0][1] * 100)

    hist_win_rate = float(valid_df["Target_Up"].mean() * 100)
    avg_ret = float(valid_df["Future_Ret"].mean() * 100)
    p10_ret = float(np.percentile(valid_df["Future_Ret"], 10) * 100)
    p90_ret = float(np.percentile(valid_df["Future_Ret"], 90) * 100)

    news_weight = 4.5 if horizon_days <= 10 else (2.5 if horizon_days <= 84 else 1.5)
    profit_chance = max(5.0, min(95.0, 0.55 * ml_up + 0.45 * hist_win_rate + (news_score * news_weight)))
    loss_chance = 100.0 - profit_chance

    return {
        "profit_chance": profit_chance,
        "loss_chance": loss_chance,
        "avg_ret": avg_ret,
        "p10_ret": p10_ret,
        "p90_ret": p90_ret,
        "latest_close": latest_close,
        "latest_sma50": latest_sma50,
        "latest_rsi": latest_rsi,
    }


def get_conviction_label(profit_chance: float) -> str:
    if profit_chance >= 60.0 or profit_chance <= 40.0:
        return "Stronger Tilt"
    if 48.0 <= profit_chance <= 52.0:
        return "Weak / Near Coin-Flip"
    return "Moderate Tilt"


def build_health_badges(fundamentals: dict) -> list[str]:
    badges = []
    roe_str = fundamentals.get("ROE (%)", "")
    de_val = fundamentals.get("Debt to Equity")
    margin_str = fundamentals.get("Operating Margin (%)", "")
    vol_str = fundamentals.get("Volatility (%)", "")

    try:
        roe_num = float(str(roe_str).replace("%", ""))
        badges.append("Strong ROE" if roe_num >= 15 else ("Decent ROE" if roe_num >= 10 else "Low ROE"))
    except ValueError:
        pass

    if isinstance(de_val, (int, float)):
        badges.append("Low Debt" if de_val < 0.5 else ("Moderate Debt" if de_val <= 1.5 else "High Debt"))

    try:
        m_num = float(str(margin_str).replace("%", ""))
        badges.append("Healthy Margin" if m_num >= 15 else "Thin Margin")
    except ValueError:
        pass

    try:
        v_num = float(str(vol_str).replace("%", ""))
        badges.append("Low Volatility" if v_num < 22 else ("Moderate Volatility" if v_num <= 35 else "High Volatility"))
    except ValueError:
        pass

    return badges if badges else ["Fundamentals Snapshot"]


@st.cache_data(ttl=900, show_spinner=False)
def build_clean_price_chart(
    clean_name: str,
    curr_sym: str,
    dates_tuple: tuple,
    open_tuple: tuple,
    close_tuple: tuple,
):
    custom_rows = []
    for op, cl in zip(open_tuple, close_tuple):
        diff = cl - op
        pct = (diff / op * 100.0) if op != 0 else 0.0
        if diff > 0:
            status_html = (
                f"<span style='color:#34d399; font-weight:700;'>"
                f"Profit +{curr_sym}{diff:,.2f} (+{pct:.2f}%)</span>"
            )
        elif diff < 0:
            status_html = (
                f"<span style='color:#fb7185; font-weight:700;'>"
                f"Loss -{curr_sym}{abs(diff):,.2f} (-{abs(pct):.2f}%)</span>"
            )
        else:
            status_html = (
                f"<span style='color:#94a3b8; font-weight:700;'>"
                f"No Change {curr_sym}0.00 (0.00%)</span>"
            )
        custom_rows.append([op, status_html])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(dates_tuple),
            y=list(close_tuple),
            customdata=custom_rows,
            mode="lines",
            name=clean_name,
            line=dict(color="#29b6f6", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(41, 182, 246, 0.12)",
            hovertemplate=(
                f"<b>{html.escape(clean_name)}</b><br>"
                "Date: <b>%{x}</b><br>"
                f"Open: <b>{curr_sym}%{{customdata[0]:,.2f}}</b><br>"
                f"Close: <b>{curr_sym}%{{y:,.2f}}</b><br>"
                "Day Result: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#071324",
        plot_bgcolor="#09182e",
        height=325,
        margin=dict(l=12, r=14, t=14, b=14),
        hovermode="x unified",
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor="rgba(125, 211, 252, 0.45)",
            spikethickness=1,
            fixedrange=False,
        ),
        yaxis=dict(
            side="right",
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.10)",
            tickprefix=curr_sym,
            fixedrange=True,
        ),
        showlegend=False,
    )
    return fig


def select_suggestion(box_key: str, selected_symbol: str):
    st.session_state[box_key] = selected_symbol


def render_news_reader_for_bundle(b: dict, b_idx: int):
    news = b["sentiment"]
    headlines = news.get("headline_scores", [])
    st.markdown(f"#### {b['country_flag']} • {b['ticker']} — {b['company_name']}")
    if not headlines:
        st.info(f"{b['ticker']} ke liye abhi recent headlines available nahi hain.")
        return

    for h_idx, h in enumerate(headlines):
        icon = "🟢" if h["label"] == "Positive" else ("🔴" if h["label"] == "Negative" else "🔵")
        heading_label = f"{icon} {h['title']} — [{h['source']}]"
        with st.expander(heading_label, expanded=(b_idx == 0 and h_idx == 0)):
            article_data = generate_hinglish_article_summary(
                clean_title=h["title"],
                raw_summary=h.get("summary", ""),
                ticker=b["ticker"],
                company_name=b["company_name"],
                label=h["label"],
                source=h["source"],
            )
            st.markdown(
                build_news_visual_svg(
                    ticker=b["ticker"],
                    company_name=b["company_name"],
                    label=h["label"],
                    source=h["source"],
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="article-box">
                    <div class="article-headline">{html.escape(h['title'])}</div>
                    <div class="article-section-title">Topic: {html.escape(article_data['topic'])}</div>
                    <div class="article-text">{html.escape(article_data['report_brief'])}</div>
                    <div class="article-section-title">Easy Hinglish Explanation</div>
                    <div class="article-text">{article_data['topic_detail']}</div>
                    <div class="article-text">{article_data['impact_line']}</div>
                    <div class="article-source-footer">
                        <strong>News Source Website:</strong> {html.escape(h['source'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if h.get("link"):
                st.link_button(f"Open Original ({h['source']})", h["link"])


if "active_page" not in st.session_state:
    st.session_state["active_page"] = "home"
if "focused_stock_idx" not in st.session_state:
    st.session_state["focused_stock_idx"] = 0
if "selected_index_focus" not in st.session_state:
    st.session_state["selected_index_focus"] = None
if "show_news_panel" not in st.session_state:
    st.session_state["show_news_panel"] = False
if "show_table_panel" not in st.session_state:
    st.session_state["show_table_panel"] = False

market_is_open = is_indian_market_open_now()
status_class = "status-open" if market_is_open else "status-closed"
status_text = "MARKET OPEN (LIVE)" if market_is_open else "MARKET CLOSED (AT CLOSE)"

# --- TOP INDICES BAR ABOVE HEADING ---
idx_nifty = fetch_index_overview("^NSEI", "NIFTY 50", 25698.90, 0.20)
idx_sensex = fetch_index_overview("^BSESN", "SENSEX", 83796.94, 0.52)
idx_banknifty = fetch_index_overview("^NSEBANK", "BANK NIFTY", 57672.55, -0.13)

idx_cols = st.columns(3)
for idx_i, idx_item in enumerate([idx_nifty, idx_sensex, idx_banknifty]):
    with idx_cols[idx_i]:
        p_str = f"{idx_item['price']:,.2f}"
        pct_val = idx_item["pct"]
        pct_str = f"{pct_val:+.2f}%"
        st.metric(
            label=idx_item["label"],
            value=p_str,
            delta=pct_str,
            delta_color="normal",
        )
        if st.button(
            f"Open {idx_item['label']} Graph & News",
            key=f"idx_btn_{idx_item['symbol']}",
            use_container_width=True,
        ):
            st.session_state["selected_index_focus"] = idx_item["symbol"]

# --- HEADING ---
st.markdown(
    f"""
    <div class="top-header">
        <span class="top-title">📈 Stocks Analyzer</span>
        <span class="status-chip {status_class}">{status_text}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("1. Duration & Range")
    period = st.selectbox("Historical Data Range", ["2y", "5y"], index=1)

    horizon_type = st.radio(
        "Duration Type",
        ["Custom Months (e.g. 2 Months)", "Intraday / 1 Session", "Long-Term (1–3 Years)"],
        index=0,
    )

    if horizon_type == "Custom Months (e.g. 2 Months)":
        months_val = st.number_input("Kitne Months ke liye?", min_value=1, max_value=36, value=2, step=1)
        selected_days = int(months_val * 21)
        selected_label = f"{months_val} Month(s) (~{selected_days} trading days)"
    elif horizon_type == "Intraday / 1 Session":
        selected_days = 1
        selected_label = "Intraday / Next Session (1D)"
    else:
        years_val = st.selectbox("Long-Term Kitne Saal?", [1, 2, 3], index=0)
        selected_days = int(years_val * 252)
        selected_label = f"{years_val} Year(s) (~{selected_days} trading days)"

    st.header("Stocks")
    default_slots = ["BPCL.NS", "TCS.NS", "AAPL", "RELIANCE.NS", "NVDA", "ITC.NS", "TSLA"]
    slot_values = []

    for i in range(7):
        box_key = f"stock_box_{i}"
        if box_key not in st.session_state:
            st.session_state[box_key] = default_slots[i]

        val = st.text_input(
            f"Stock {i + 1}",
            key=box_key,
            placeholder="bpcl, tata, apple...",
        )
        live_opts = search_global_stocks_online(val, limit=3)
        if live_opts:
            for opt_idx, opt in enumerate(live_opts):
                short_name = opt["name"][:20]
                flag_tag = opt.get("flag_badge", "🌐 Global")
                st.button(
                    f"↳ {flag_tag} • {opt['symbol']} • {short_name}",
                    key=f"pick_{i}_{opt_idx}_{opt['symbol']}",
                    on_click=select_suggestion,
                    args=(box_key, opt["symbol"]),
                    use_container_width=True,
                )
        slot_values.append(val)

    st.header("3. Risk Calculator")
    invest_amount = st.number_input("Sample Amount", min_value=500, max_value=10000000, value=10000, step=500)
    st.button("Update Analysis", type="primary", use_container_width=True)

# --- FOCUSED INDEX VIEW WHEN CLICKED FROM TOP BAR ---
focused_sym = st.session_state.get("selected_index_focus")
if focused_sym:
    matched_idx = next((x for x in [idx_nifty, idx_sensex, idx_banknifty] if x["symbol"] == focused_sym), None)
    if matched_idx:
        st.markdown(f"### {matched_idx['label']} ({matched_idx['symbol']}) — Graph, Details & News")
        if st.button("← Back"):
            st.session_state["selected_index_focus"] = None
            st.rerun()

        st.metric(
            label=f"{matched_idx['label']} Price",
            value=f"{matched_idx['price']:,.2f}",
            delta=f"{matched_idx['pct']:+.2f}%",
        )
        if matched_idx["df"] is not None and not matched_idx["df"].empty:
            idx_df = add_technical_indicators(matched_idx["df"]).tail(120)
            st.plotly_chart(
                build_clean_price_chart(
                    matched_idx["label"],
                    "₹",
                    tuple(idx_df["Date"].dt.strftime("%Y-%m-%d").tolist()),
                    tuple(idx_df["Open"].round(2).tolist()),
                    tuple(idx_df["Close"].round(2).tolist()),
                ),
                use_container_width=True,
                config={"displaylogo": False, "scrollZoom": False},
                key=f"idx_chart_{matched_idx['symbol']}",
            )
        idx_news = fetch_and_score_news(matched_idx["label"], company_name=matched_idx["label"], ticker_full=matched_idx["symbol"], max_items=4)
        render_news_reader_for_bundle(
            {
                "ticker": matched_idx["symbol"],
                "company_name": matched_idx["label"],
                "country_flag": "🇮🇳 India",
                "sentiment": idx_news,
            },
            0,
        )
        st.divider()

# --- COLLECT UNIQUE STOCKS ---
ordered_tickers = []
for raw_s in slot_values:
    fmt = resolve_online_ticker(raw_s)
    if fmt and fmt not in ordered_tickers:
        ordered_tickers.append(fmt)

if not ordered_tickers:
    st.warning("Sidebar (`>`) se kam se kam ek stock select karein.")
    st.stop()

# --- COMPUTE DATA FOR EACH STOCK ---
stock_bundles = []
for sym in ordered_tickers:
    s_clean = sym.split(".")[0]
    s_df, s_fund, curr_sym, curr_code, inr_rate, day_pct = fetch_price_and_fundamentals(sym, period=period)
    if s_df is None or s_df.empty:
        st.warning(f"'{sym}' ka data nahi mila — skip kiya gaya.")
        continue

    s_ind = add_technical_indicators(s_df)
    comp_name = str(s_fund.get("Company Name", s_clean))
    country_flag = str(s_fund.get("Country", get_country_flag_badge(sym, "", curr_code)))
    s_news = fetch_and_score_news(s_clean, company_name=comp_name, ticker_full=sym, max_items=5)
    s_score = float(s_news.get("sentiment_score", 0.0))

    s_args = (
        sym,
        period,
        tuple(s_df["Close"].round(4).tolist()),
        tuple(s_df["High"].round(4).tolist()),
        tuple(s_df["Low"].round(4).tolist()),
        tuple(s_df["Open"].round(4).tolist()),
        tuple(s_df["Volume"].tolist()),
    )
    s_res = cached_horizon_estimate_v2(*s_args, selected_days, s_score)

    stock_bundles.append({
        "ticker": sym,
        "clean_name": s_clean,
        "country_flag": country_flag,
        "curr_sym": curr_sym,
        "curr_code": curr_code,
        "inr_rate": inr_rate,
        "day_pct": day_pct,
        "company_name": comp_name,
        "df": s_ind,
        "fundamentals": s_fund,
        "sentiment": s_news,
        "res": s_res,
    })

if not stock_bundles:
    st.stop()

# --- TOP ACTION BAR: HOME | DETAILS & GRAPHS | NEWS | COMPARISON TABLE ---
nav1, nav2, nav3, nav4 = st.columns(4)
with nav1:
    if st.button(
        "🏠 Home",
        type="primary" if st.session_state["active_page"] == "home" else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_page"] = "home"
        st.rerun()
with nav2:
    if st.button(
        "📊 Details & Graphs",
        type="primary" if st.session_state["active_page"] == "details" else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_page"] = "details"
        st.rerun()
with nav3:
    news_btn_label = "📰 News (Hide)" if st.session_state["show_news_panel"] else "📰 News"
    if st.button(news_btn_label, key="toggle_news_btn", use_container_width=True):
        st.session_state["show_news_panel"] = not st.session_state["show_news_panel"]
        st.rerun()
with nav4:
    table_btn_label = "📋 Comparison Table (Hide)" if st.session_state["show_table_panel"] else "📋 Comparison Table"
    if st.button(table_btn_label, key="toggle_table_btn", use_container_width=True):
        st.session_state["show_table_panel"] = not st.session_state["show_table_panel"]
        st.rerun()

# --- NEWS PANEL (WHEN CLICKED) ---
if st.session_state["show_news_panel"]:
    st.markdown("### 📰 News — Line-Wise Companies Price & Profit/Loss %")
    for b_idx, b in enumerate(stock_bundles):
        csym = b["curr_sym"]
        ccode = b["curr_code"]
        px_val = b["res"]["latest_close"]
        pct_val = b["day_pct"]
        color_hex = "#34d399" if pct_val >= 0 else "#fb7185"
        st.markdown(
            f"""
            <div class="line-stock-row">
                <strong>{b_idx + 1}. {html.escape(b['company_name'])}</strong> ({html.escape(b['ticker'])}) —
                <strong>{csym}{px_val:,.2f}</strong> ({html.escape(ccode)})
                <span style="color:{color_hex}; font-weight:700; margin-left:8px;">{pct_val:+.2f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_news_reader_for_bundle(b, b_idx)
    st.divider()

# --- COMPARISON TABLE PANEL (SAME FORMAT SIDE-BY-SIDE BUTTON) ---
if st.session_state["show_table_panel"]:
    st.markdown(f"### 📋 Comparison Table — All {len(stock_bundles)} Stocks ({selected_label})")
    table_rows = []
    for b in stock_bundles:
        res = b["res"]
        fund = b["fundamentals"]
        news = b["sentiment"]
        csym = b["curr_sym"]
        ccode = b["curr_code"]
        is_foreign = ccode != "INR"
        inr_val_str = f"₹{res['latest_close'] * b['inr_rate']:,.2f}" if is_foreign else "—"
        density_k = next((k for k in fund.keys() if "Density" in k or "Supply" in k), "Stock Density")
        rev_k = next((k for k in fund.keys() if k.startswith("Revenue")), "Revenue")
        prof_k = next((k for k in fund.keys() if k.startswith("Net Profit")), "Net Profit")

        table_rows.append({
            "Country": b["country_flag"],
            "Ticker": b["ticker"],
            "Company": b["company_name"],
            "Price": f"{csym}{res['latest_close']:,.2f} ({ccode})",
            "Day %": f"{b['day_pct']:+.2f}%",
            "Price (INR ₹)": inr_val_str,
            "Profit Chance": f"{res['profit_chance']:.1f}%",
            "Loss Chance": f"{res['loss_chance']:.1f}%",
            "Volatility": str(fund.get("Volatility (%)", "N/A")),
            "Promoter (%)": str(fund.get("Promoter / Insider (%)", "N/A")),
            "ROE (%)": str(fund.get("ROE (%)", "N/A")),
            "Density": str(fund.get(density_k, "N/A")),
            "Revenue": str(fund.get(rev_k, "N/A")),
            "Net Profit": str(fund.get(prof_k, "N/A")),
            "P/E": str(fund.get("P/E Ratio", "N/A")),
            "Debt/Eq": str(fund.get("Debt to Equity", "N/A")),
            "News": news.get("overall_sentiment", "Neutral"),
        })

    final_df = pd.DataFrame(table_rows)
    st.dataframe(final_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Download Comparison CSV",
        data=final_df.to_csv(index=False).encode("utf-8"),
        file_name="stocks_comparison_table.csv",
        mime="text/csv",
    )
    st.divider()

# --- PAGE 1: HOME PAGE (ONLY 7 CHOSEN STOCKS: NAME + PRICE + PROFIT/LOSS %) ---
if st.session_state["active_page"] == "home":
    st.markdown("### 🏠 Watchlist Home")
    for row_start in range(0, len(stock_bundles), 2):
        row_cols = st.columns(2)
        for col_offset in range(2):
            idx = row_start + col_offset
            if idx >= len(stock_bundles):
                break
            b = stock_bundles[idx]
            csym = b["curr_sym"]
            px_val = b["res"]["latest_close"]
            pct_val = b["day_pct"]
            is_gain = pct_val >= 0
            card_cls = "home-stock-card-gain" if is_gain else "home-stock-card-loss"
            badge_cls = "home-badge-gain" if is_gain else "home-badge-loss"
            arrow = "▲" if is_gain else "▼"

            with row_cols[col_offset]:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="home-card-name">{html.escape(b['company_name'])}</div>
                        <div class="home-card-bottom">
                            <span class="home-card-price">{csym}{px_val:,.2f}</span>
                            <span class="{badge_cls}">{arrow} {pct_val:+.2f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"View {b['clean_name']} Graph & Analysis →",
                    key=f"home_open_{b['ticker']}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state["focused_stock_idx"] = idx
                    st.session_state["active_page"] = "details"
                    st.rerun()

# --- PAGE 2: DETAILS & GRAPHS ---
else:
    st.markdown(f"### Stock Details & Graphs ({selected_label})")

    for idx, b in enumerate(stock_bundles):
        res = b["res"]
        fund = b["fundamentals"]
        csym = b["curr_sym"]
        ccode = b["curr_code"]
        inr_rate = b["inr_rate"]
        cflag = b["country_flag"]
        latest_close = res["latest_close"]
        inr_price = latest_close * inr_rate
        is_foreign = ccode != "INR"

        p_chance = res["profit_chance"]
        l_chance = res["loss_chance"]
        conviction = get_conviction_label(p_chance)
        bias = "Bullish Tilt" if p_chance >= 58 else ("Bearish Tilt" if l_chance >= 58 else "Balanced / Mixed")

        foreign_header_tag = f" ({csym}{latest_close:.2f} ≈ ₹{inr_price:,.2f})" if is_foreign else f" ({csym}{latest_close:,.2f})"

        with st.expander(
            f"{idx + 1}. {cflag} • {b['ticker']} ({b['company_name']}){foreign_header_tag} — Profit: {p_chance:.1f}%",
            expanded=(idx == st.session_state.get("focused_stock_idx", 0)),
        ):
            if is_foreign:
                fx_col1, fx_col2 = st.columns(2)
                with fx_col1:
                    st.markdown(
                        f"""
                        <div class="fx-card-local">
                            <div class="fx-label">{html.escape(cflag)} Stock Price ({ccode})</div>
                            <div class="fx-value">{csym}{latest_close:,.2f}</div>
                            <div class="fx-sub">Original Market Currency</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with fx_col2:
                    st.markdown(
                        f"""
                        <div class="fx-card-inr">
                            <div class="fx-label-inr">🇮🇳 Indian Currency Price (INR ₹)</div>
                            <div class="fx-value">₹{inr_price:,.2f}</div>
                            <div class="fx-sub">Rate: 1 {ccode} = ₹{inr_rate:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Price", f"{csym}{latest_close:,.2f}", delta=f"{b['day_pct']:+.2f}%")
            m2.metric("Profit Chance", f"{p_chance:.1f}%", delta=bias)
            m3.metric("Loss Chance", f"{l_chance:.1f}%", delta_color="inverse")
            m4.metric("Conviction", conviction)

            st.progress(int(round(p_chance)), text=f"Profit Chance: {p_chance:.1f}%  |  Loss Chance: {l_chance:.1f}%")

            b_col1, b_col2, b_col3, b_col4 = st.columns(4)
            b_col1.metric("Price", f"{csym}{latest_close:,.2f}")
            b_col2.metric("ROE (%)", str(fund.get("ROE (%)", "N/A")))

            density_key = next((k for k in fund.keys() if "Density" in k or "Supply" in k), "Stock Density")
            rev_key = next((k for k in fund.keys() if k.startswith("Revenue")), "Revenue")
            prof_key = next((k for k in fund.keys() if k.startswith("Net Profit")), "Net Profit")

            b_col3.metric(density_key, str(fund.get(density_key, "N/A")))
            b_col4.metric("50-Day Avg", f"{csym}{res['latest_sma50']:,.2f}")

            f2_col1, f2_col2, f2_col3, f2_col4 = st.columns(4)
            f2_col1.metric(rev_key, str(fund.get(rev_key, "N/A")))
            f2_col2.metric(prof_key, str(fund.get(prof_key, "N/A")))
            f2_col3.metric("Operating Margin", str(fund.get("Operating Margin (%)", "N/A")))
            f2_col4.metric("Debt / Equity", str(fund.get("Debt to Equity", "N/A")))

            pv_col1, pv_col2, pv_col3, pv_col4 = st.columns(4)
            pv_col1.metric("Promoter / Insider (%)", str(fund.get("Promoter / Insider (%)", "N/A")))
            pv_col2.metric("Volatility (%)", str(fund.get("Volatility (%)", "N/A")))
            pv_col3.metric("RSI (14)", f"{res['latest_rsi']:.1f}")
            pv_col4.metric("Exchange", str(fund.get("Exchange", "Global")))

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Avg Historical Return", f"{res['avg_ret']:+.1f}%")
            r2.metric("10% Worst Move", f"{res['p10_ret']:+.1f}%")
            r3.metric("10% Best Move", f"{res['p90_ret']:+.1f}%")
            r4.metric(
                f"{csym}{invest_amount:,.0f} Est. Range",
                f"{csym}{invest_amount * res['p10_ret'] / 100:+,.0f} to {csym}{invest_amount * res['p90_ret'] / 100:+,.0f}",
            )

            badges_html = "".join(f'<span class="pill-badge">{tag}</span>' for tag in build_health_badges(fund))
            st.markdown(f"**Performance Tags:** {badges_html}", unsafe_allow_html=True)

            plot_tail = b["df"].tail(120)
            st.plotly_chart(
                build_clean_price_chart(
                    b["ticker"],
                    csym,
                    tuple(plot_tail["Date"].dt.strftime("%Y-%m-%d").tolist()),
                    tuple(plot_tail["Open"].round(2).tolist()),
                    tuple(plot_tail["Close"].round(2).tolist()),
                ),
                use_container_width=True,
                config={"displaylogo": False, "scrollZoom": False},
                key=f"clean_graph_{b['ticker']}_{idx}",
            )
