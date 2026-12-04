import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import yfinance as yf


st.set_page_config(
    page_title="AI Stock Market Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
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
            padding: 18px 22px;
            margin-bottom: 14px;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
        }
        .top-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 4px 0;
        }
        .top-subtitle {
            font-size: 0.9rem;
            color: #7dd3fc;
            margin: 0;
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
        .level-box {
            background: rgba(13, 31, 56, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 12px;
            padding: 12px 16px;
            margin: 10px 0 12px 0;
            font-size: 0.95rem;
            color: #e2e8f0;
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
            font-size: 1.35rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .fx-sub {
            font-size: 0.75rem;
            color: #cbd5e1;
            margin-top: 2px;
        }
        [data-testid="stMetric"] {
            background: rgba(15, 35, 62, 0.82);
            border: 1px solid rgba(125, 211, 252, 0.16);
            border-radius: 12px;
            padding: 12px 14px;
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
                font-size: 1.28rem;
            }
            .top-header, .level-box, .fx-card-local, .fx-card-inr {
                padding: 11px 13px;
            }
            .fx-value {
                font-size: 1.15rem;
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


@st.cache_data(ttl=900, show_spinner=False)
def search_global_stocks_online(query: str, limit: int = 4) -> list[dict]:
    q = query.strip()
    if not q:
        return [
            {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "exchange": "NSE"},
            {"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ"},
            {"symbol": "AMZN", "name": "Amazon.com Inc.", "exchange": "NASDAQ"},
            {"symbol": "NVDA", "name": "NVIDIA Corporation", "exchange": "NASDAQ"},
        ][:limit]

    keyword_hints = {
        "AWS": "AMZN",
        "AMAZON": "AMZN",
        "GOOGLE": "GOOGL",
        "FACEBOOK": "META",
        "TATA": "TCS.NS",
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
                    results.append({"symbol": sym, "name": name, "exchange": exch})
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
                results.append({"symbol": sym, "name": name, "exchange": exch})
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


@st.cache_data(ttl=900, show_spinner=False)
def fetch_price_and_fundamentals(ticker_symbol: str, period: str = "5y"):
    stock = yf.Ticker(ticker_symbol)
    price_df = stock.history(period=period)
    if price_df.empty:
        return None, {}, "$", "USD", 85.0

    price_df = price_df[["Open", "High", "Low", "Close", "Volume"]].reset_index()
    price_df["Date"] = pd.to_datetime(price_df["Date"]).dt.tz_localize(None)

    info = {}
    try:
        info = stock.info or {}
    except Exception:
        info = {}

    curr_code = str(info.get("currency") or ("INR" if ticker_symbol.endswith((".NS", ".BO")) else "USD")).upper().strip()
    curr_sym = get_currency_symbol(curr_code, ticker_symbol)
    inr_rate = get_inr_exchange_rate(curr_code)

    market_cap_raw = info.get("marketCap")
    debt_to_equity_raw = info.get("debtToEquity")
    op_margin_raw = info.get("operatingMargins")
    roe_raw = info.get("returnOnEquity")
    promoter_raw = info.get("heldPercentInsiders")

    scale_div = 1e7 if curr_sym == "₹" else 1e6
    cap_label = "Market Cap (Cr ₹)" if curr_sym == "₹" else f"Market Cap (M {curr_sym.strip()})"

    fundamentals = {
        "Company Name": info.get("longName") or info.get("shortName") or ticker_symbol,
        "Exchange": info.get("exchange", "Global"),
        "Current Price": info.get("currentPrice", round(float(price_df["Close"].iloc[-1]), 2)),
        cap_label: round(market_cap_raw / scale_div, 2) if market_cap_raw else "N/A",
        "P/E Ratio": round(info["trailingPE"], 2) if info.get("trailingPE") else "N/A",
        "Debt to Equity": round(debt_to_equity_raw / 100, 2) if debt_to_equity_raw is not None else "N/A",
        "Operating Margin (%)": round(op_margin_raw * 100, 2) if op_margin_raw is not None else "N/A",
        "ROE (%)": round(roe_raw * 100, 2) if roe_raw is not None else "N/A",
        "Promoter / Insider (%)": round(promoter_raw * 100, 2) if promoter_raw is not None else "N/A",
    }
    return price_df, fundamentals, curr_sym, curr_code, inr_rate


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
                title = (item.findtext("title") or "").strip()
                source_el = item.find("source")
                source = (
                    source_el.text.strip()
                    if source_el is not None and source_el.text
                    else "Global Finance"
                )
                norm_title = title.lower()
                if title and norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    articles.append({"title": title, "source": source})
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
    de = fundamentals.get("Debt to Equity")
    roe = fundamentals.get("ROE (%)")
    pe = fundamentals.get("P/E Ratio")
    margin = fundamentals.get("Operating Margin (%)")

    if isinstance(de, (int, float)):
        badges.append("Low Debt (< 0.5)" if de < 0.5 else ("Moderate Debt" if de <= 1.5 else "High Debt (> 1.5)"))
    if isinstance(roe, (int, float)):
        badges.append("Strong ROE (> 15%)" if roe >= 15 else ("Decent ROE" if roe >= 10 else "Low ROE (< 10%)"))
    if isinstance(pe, (int, float)):
        badges.append("Moderate P/E" if pe <= 25 else ("Rich P/E" if pe <= 45 else "High P/E Check"))
    if isinstance(margin, (int, float)):
        badges.append("Healthy Margin" if margin >= 15 else "Thin Margin")
    return badges if badges else ["Limited Fundamentals"]


@st.cache_data(ttl=900, show_spinner=False)
def build_clean_price_chart(clean_name: str, curr_sym: str, dates_tuple: tuple, close_tuple: tuple):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(dates_tuple),
            y=list(close_tuple),
            mode="lines",
            name="Close Price",
            line=dict(color="#38bdf8", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9, 22, 41, 0.72)",
        height=320,
        margin=dict(l=18, r=18, t=16, b=18),
        yaxis_title=f"Close Price ({curr_sym})",
        showlegend=False,
    )
    return fig


def select_suggestion(box_key: str, selected_symbol: str):
    st.session_state[box_key] = selected_symbol


# --- TOP HEADER ---
st.markdown(
    """
    <div class="top-header">
        <div class="top-title">📈 AI Stock Market Analyzer</div>
        <p class="top-subtitle">7 Separate Stock Boxes • Global Search + Foreign-to-INR (₹) Box • World Financial News & Clean Graphs</p>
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

    st.header("2. 7 Alag-Alag Stock Boxes (Online Search)")
    st.caption("Koi bhi stock ya company naam (capital/small) likhein — neeche live options aayenge, click karke chunein.")
    default_slots = ["TCS.NS", "AAPL", "MSFT", "RELIANCE.NS", "NVDA", "ITC.NS", "TSLA"]
    slot_values = []

    for i in range(7):
        box_key = f"stock_box_{i}"
        if box_key not in st.session_state:
            st.session_state[box_key] = default_slots[i]

        val = st.text_input(
            f"Stock {i + 1}",
            key=box_key,
            placeholder="Type e.g. amazon, tata, reliance, apple...",
        )
        live_opts = search_global_stocks_online(val, limit=3)
        if live_opts:
            for opt_idx, opt in enumerate(live_opts):
                short_name = opt["name"][:22]
                exch_tag = f" ({opt['exchange']})" if opt["exchange"] else ""
                st.button(
                    f"↳ {opt['symbol']} • {short_name}{exch_tag}",
                    key=f"pick_{i}_{opt_idx}_{opt['symbol']}",
                    on_click=select_suggestion,
                    args=(box_key, opt["symbol"]),
                    use_container_width=True,
                )
        slot_values.append(val)

    st.header("3. Risk Calculator")
    invest_amount = st.number_input("Sample Amount", min_value=500, max_value=10000000, value=10000, step=500)
    st.button("Update Analysis", type="primary", use_container_width=True)

# --- COLLECT UNIQUE STOCKS ---
ordered_tickers = []
for raw_s in slot_values:
    fmt = resolve_online_ticker(raw_s)
    if fmt and fmt not in ordered_tickers:
        ordered_tickers.append(fmt)

if not ordered_tickers:
    st.warning("Kam se kam ek stock box mein symbol ya company naam daalein (jaise TCS, Apple, Amazon).")
    st.stop()

# --- COMPUTE DATA FOR EACH STOCK ---
stock_bundles = []
for sym in ordered_tickers:
    s_clean = sym.split(".")[0]
    s_df, s_fund, curr_sym, curr_code, inr_rate = fetch_price_and_fundamentals(sym, period=period)
    if s_df is None or s_df.empty:
        st.warning(f"'{sym}' ka data nahi mila — skip kiya gaya.")
        continue

    s_ind = add_technical_indicators(s_df)
    comp_name = str(s_fund.get("Company Name", s_clean))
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
        "curr_sym": curr_sym,
        "curr_code": curr_code,
        "inr_rate": inr_rate,
        "company_name": comp_name,
        "df": s_ind,
        "fundamentals": s_fund,
        "sentiment": s_news,
        "res": s_res,
    })

if not stock_bundles:
    st.stop()

# --- TOP OPTIONS / TABS ---
tab_stocks, tab_table, tab_news = st.tabs([
    "📌 Stock-by-Stock Info & Graphs",
    "📋 Final Comparison Table (All Stocks)",
    "📰 Global News & Risk Note",
])

with tab_stocks:
    st.markdown(f"### Har Stock Ki Poori Detail + Apna Alag Graph ({selected_label})")
    st.caption("Kisi bhi stock ko kholein — other country ke stock ke price ke just bagal mein Indian Rupee (₹) box dikhega.")

    for idx, b in enumerate(stock_bundles):
        res = b["res"]
        fund = b["fundamentals"]
        csym = b["curr_sym"]
        ccode = b["curr_code"]
        inr_rate = b["inr_rate"]
        latest_close = res["latest_close"]
        inr_price = latest_close * inr_rate
        is_foreign = ccode != "INR"

        p_chance = res["profit_chance"]
        l_chance = res["loss_chance"]
        conviction = get_conviction_label(p_chance)
        bias = "Bullish Tilt" if p_chance >= 58 else ("Bearish Tilt" if l_chance >= 58 else "Balanced / Mixed")

        foreign_header_tag = f" ({csym}{latest_close:.2f} ≈ ₹{inr_price:,.2f})" if is_foreign else f" ({csym}{latest_close:,.2f})"

        with st.expander(
            f"{idx + 1}. {b['ticker']} ({b['company_name']}){foreign_header_tag} — Profit: {p_chance:.1f}% | Loss: {l_chance:.1f}%",
            expanded=(idx == 0),
        ):
            if is_foreign:
                # Foreign stock: Country currency box + right beside it Indian Rupee (₹) box
                fx_col1, fx_col2 = st.columns(2)
                with fx_col1:
                    st.markdown(
                        f"""
                        <div class="fx-card-local">
                            <div class="fx-label">🌍 Stock Price ({ccode})</div>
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
            m1.metric("Closing Price", f"{csym}{latest_close:,.2f}")
            m2.metric("Profit Chance", f"{p_chance:.1f}%", delta=bias)
            m3.metric("Loss Chance", f"{l_chance:.1f}%", delta_color="inverse")
            m4.metric("Conviction", conviction)

            st.progress(int(round(p_chance)), text=f"Profit Chance: {p_chance:.1f}%  |  Loss Chance: {l_chance:.1f}%")

            st.markdown(
                f"""
                <div class="level-box">
                    <strong>Closing Price:</strong> {csym}{latest_close:,.2f}
                    {"&nbsp;|&nbsp; <strong>In INR:</strong> ₹" + f"{inr_price:,.2f}" if is_foreign else ""}
                    &nbsp;|&nbsp; <strong>50-Day Average:</strong> {csym}{res['latest_sma50']:,.2f}
                    &nbsp;|&nbsp; <strong>RSI (14):</strong> {res['latest_rsi']:.1f}
                </div>
                """,
                unsafe_allow_html=True,
            )

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Avg Historical Return", f"{res['avg_ret']:+.1f}%")
            r2.metric("10% Worst Move", f"{res['p10_ret']:+.1f}%")
            r3.metric("10% Best Move", f"{res['p90_ret']:+.1f}%")
            r4.metric(
                f"{csym}{invest_amount:,.0f} Est. Range",
                f"{csym}{invest_amount * res['p10_ret'] / 100:+,.0f} to {csym}{invest_amount * res['p90_ret'] / 100:+,.0f}",
            )

            badges_html = "".join(f'<span class="pill-badge">{tag}</span>' for tag in build_health_badges(fund))
            st.markdown(f"**Health Tags:** {badges_html}", unsafe_allow_html=True)

            f_cols = st.columns(4)
            f_keys = [k for k in fund.keys() if k != "Company Name"]
            for f_idx, key in enumerate(f_keys):
                val_str = f"{csym}{fund[key]}" if key == "Current Price" and isinstance(fund[key], (int, float)) else str(fund[key])
                f_cols[f_idx % 4].metric(key, val_str)

            plot_tail = b["df"].tail(120)
            st.plotly_chart(
                build_clean_price_chart(
                    b["ticker"],
                    csym,
                    tuple(plot_tail["Date"].dt.strftime("%Y-%m-%d").tolist()),
                    tuple(plot_tail["Close"].round(2).tolist()),
                ),
                use_container_width=True,
                key=f"clean_graph_{b['ticker']}_{idx}",
            )

with tab_table:
    st.markdown(f"### Final Master Comparison Table — All {len(stock_bundles)} Stocks ({selected_label})")
    table_rows = []
    for b in stock_bundles:
        res = b["res"]
        fund = b["fundamentals"]
        news = b["sentiment"]
        csym = b["curr_sym"]
        ccode = b["curr_code"]
        is_foreign = ccode != "INR"
        inr_val_str = f"₹{res['latest_close'] * b['inr_rate']:,.2f}" if is_foreign else "—"
        table_rows.append({
            "Ticker": b["ticker"],
            "Company": b["company_name"],
            "Price (Country)": f"{csym}{res['latest_close']:,.2f} ({ccode})",
            "Price (INR ₹)": inr_val_str,
            "50-Day Avg": f"{csym}{res['latest_sma50']:,.2f}",
            "RSI (14)": f"{res['latest_rsi']:.1f}",
            "Profit Chance": f"{res['profit_chance']:.1f}%",
            "Loss Chance": f"{res['loss_chance']:.1f}%",
            "Conviction": get_conviction_label(res["profit_chance"]),
            "Avg Return": f"{res['avg_ret']:+.1f}%",
            "10th–90th %ile": f"{res['p10_ret']:+.1f}% to {res['p90_ret']:+.1f}%",
            "Est. Range": f"{csym}{invest_amount * res['p10_ret'] / 100:+,.0f} to {csym}{invest_amount * res['p90_ret'] / 100:+,.0f}",
            "P/E": str(fund.get("P/E Ratio", "N/A")),
            "Debt/Eq": str(fund.get("Debt to Equity", "N/A")),
            "ROE (%)": str(fund.get("ROE (%)", "N/A")),
            "News": news.get("overall_sentiment", "Neutral"),
        })

    final_df = pd.DataFrame(table_rows)
    st.dataframe(final_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="⬇️ Download Full Comparison CSV",
        data=final_df.to_csv(index=False).encode("utf-8"),
        file_name="stocks_full_comparison.csv",
        mime="text/csv",
    )

with tab_news:
    st.markdown("### Global Financial News Headlines & Disclaimer")
    st.caption("Sources: Reuters, CNBC, MarketWatch, Yahoo Finance & Global Market RSS feeds (no API key required).")
    for b in stock_bundles:
        news = b["sentiment"]
        st.markdown(f"**{b['ticker']}** ({b['company_name']}) — `{news.get('overall_sentiment', 'Neutral')}` ({float(news.get('sentiment_score', 0)):+.2f})")
        headlines = news.get("headline_scores", [])
        if headlines:
            for h in headlines:
                st.write(f"- **[{h['label']} | {h['score']:+.2f}]** {h['title']} *({h['source']})*")
        else:
            st.write("- Recent 7-day global headlines not available for this ticker.")

    st.warning(
        "Yeh tool sirf educational aur historical research ke liye hai. "
        "Past performance aur statistical estimates future returns ya profit/loss ki guarantee nahi dete — financial advice nahi hai."
    )
