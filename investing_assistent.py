import streamlit as st
import yfinance as yf
import requests
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta
from langdetect import detect
from googletrans import Translator

st.set_page_config(page_title="AI 投資決策助理", page_icon=":robot_face:", layout="centered")
st.title("💹 AI 投資決策助理")
st.write("輸入美股公司名稱或股票代碼，AI用中文或英文自動回覆（Buy/Hold/Sell 建議）。")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

TICKER_MAP = {
    "TSLA": "Tesla", "AAPL": "Apple", "GOOG": "Google", "MSFT": "Microsoft", "META": "Meta",
    "AMZN": "Amazon", "NVDA": "Nvidia", "JPM": "JPMorgan", "V": "Visa", "UNH": "UnitedHealth"
}

def extract_ticker(user_input):
    for tk, name in TICKER_MAP.items():
        if tk.lower() in user_input.lower() or name.lower() in user_input.lower():
            return tk, name
    return user_input.upper(), user_input

def get_alpha_kline(symbol, api_key, outputsize='compact'):
    url = (
        f"https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={symbol}&outputsize={outputsize}&apikey={api_key}"
    )
    resp = requests.get(url)
    data = resp.json()
    if "Time Series (Daily)" not in data:
        return None
    df = pd.DataFrame(data["Time Series (Daily)"]).T
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df.iloc[-65:]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.rename(columns={"5. adjusted close": "Close"}, inplace=True)
    return df

def get_stock_prompt(ticker, company, gnews_api_key, lang="zh", av_api_key="A3VBNBNB159B21DG"):
    stock = yf.Ticker(ticker)
    prompt_points = []
    # ========== K線&技術指標 ==========
    df_price = None
    try:
        df_price = stock.history(period="6mo")
        if df_price.shape[0] < 40:
            raise ValueError("資料太少")
        df_price = df_price[-65:]
    except Exception:
        df_price = get_alpha_kline(ticker, av_api_key)
    # K線
    if (df_price is not None) and (df_price.shape[0] >= 40):
        latest = df_price.iloc[-1]
        earliest = df_price.iloc[0]
        pct_chg = (latest['Close'] - earliest['Close']) / earliest['Close'] * 100
        kline_summary = f"過去三個月: ${earliest['Close']:.2f} → ${latest['Close']:.2f}，變動: {pct_chg:.1f}%"
        prompt_points.append(f"2. 近期三個月走勢：{kline_summary}")
        # 技術指標
        try:
            ma5 = df_price["Close"].rolling(window=5).mean().iloc[-1]
            ma20 = df_price["Close"].rolling(window=20).mean().iloc[-1]
            rsi14 = ta.rsi(df_price["Close"], length=14).iloc[-1]
            macd_res = ta.macd(df_price["Close"])
            macd_hist = macd_res["MACDh_12_26_9"].iloc[-1] if "MACDh_12_26_9" in macd_res else None
            tech_summary = f"5日均線：{ma5:.2f}，20日均線：{ma20:.2f}，RSI(14)：{rsi14:.1f}，MACD柱：{macd_hist:.2f}"
            prompt_points.append(f"3. 技術指標：{tech_summary}")
        except Exception:
            pass
    # ========== 歷史財報事件 ==========
    earning_moves = []
    try:
        edf = stock.get_earnings_dates(limit=5)
        for i in range(min(5, len(edf))):
            edate = edf.index[i]
            price_on = None
            price_7d = None
            if df_price is not None:
                df_nearest = df_price.iloc[(df_price.index - edate).days.abs().argsort()[:1]]
                price_on = df_nearest['Close'].values[0] if not df_nearest.empty else None
                future_idx = df_price.index.get_indexer([edate + timedelta(days=7)], method='nearest')[0] if (len(df_price) > 7) else None
                price_7d = df_price.iloc[future_idx]['Close'] if (future_idx is not None and future_idx < len(df_price)) else None
            if price_on and price_7d:
                change = (price_7d - price_on) / price_on * 100
                earning_moves.append(change)
        if earning_moves:
            avg_earning_move = sum(earning_moves) / len(earning_moves)
            earning_msg = f"最近5次財報後7天平均漲跌：{avg_earning_move:+.1f}%"
            prompt_points.append(f"4. 歷史財報事件（近五次財報公布後七天漲跌）：{earning_msg}")
    except Exception:
        pass
    # ========== 新聞 ==========
    today = datetime.now().strftime("%Y-%m-%d")
    start_day = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    QUERY = f'"{company}" OR "{ticker}"'
    url = (
        f"https://gnews.io/api/v4/search"
        f"?q={QUERY}&lang=zh&token={gnews_api_key}&max=3"
        f"&from={start_day}&to={today}"
    )
    try:
        resp = requests.get(url)
        data = resp.json()
        if "articles" in data and data["articles"]:
            news_summary = ""
            for n, article in enumerate(data["articles"], 1):
                news_summary += f"{n}. {article.get('title','')}（{article.get('source',{}).get('name','')}）\n"
            prompt_points.append(f"5. 近期新聞摘要：\n{news_summary.strip()}")
    except Exception:
        pass
    # ========== 財報摘要 ==========
    try:
        info = stock.info
        financial_summary = (
            f"收入：{info.get('totalRevenue', 'N/A')}，EPS：{info.get('trailingEps', 'N/A')}，PE：{info.get('trailingPE', 'N/A')}，"
            f"現金流：{info.get('operatingCashflow', 'N/A')}，負債比：{info.get('debtToEquity', 'N/A')}"
        )
        prompt_points.append(f"6. 主要財報：{financial_summary}")
    except Exception:
        pass

    # ===== Prompt 組裝與標準化 =====
    points = "\n".join(prompt_points)
    prompt = f"""
你是一位專業投資分析師。請**用繁體中文**條列分析並引用所有資料（若某項資料未顯示，請略過不要分析）：
1. 股票：{ticker}（{company}）
{points}

請**逐點引用以上資料**。最後請你明確給出「買進」、「觀望」或「賣出」結論（用繁體中文），並說明你的理由。不得用英文。
"""
    return prompt

def llama3_ollama(prompt, model="wangshenzhi/gemma2-9b-chinese-chat:latest"):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["response"]
    except Exception as e:
        return f"LLM error: {e}"

GNEWS_API_KEY = ""
AV_API_KEY = ""

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

translator = Translator()

def auto_translate_response(response, lang):
    if not response or not isinstance(response, str) or response.strip() == "":
        return response

    try:
        resp_lang = detect(response)
    except:
        resp_lang = None

    # 檢查用戶要中文且回覆非中文才翻譯
    if lang == "zh":
        if resp_lang not in ["zh-cn", "zh-tw"]:
            try:
                # 若 response 幾乎全為英文字母，也一定翻譯
                if sum(c.isalpha() for c in response) / max(1, len(response)) > 0.5:
                    translated = translator.translate(response, dest='zh-tw')
                    return translated.text if hasattr(translated, "text") else response
                else:
                    translated = translator.translate(response, dest='zh-tw')
                    return translated.text if hasattr(translated, "text") else response
            except Exception:
                return response
        else:
            return response
    elif lang == "en":
        if resp_lang != "en":
            try:
                if sum('\u4e00' <= c <= '\u9fff' for c in response) / max(1, len(response)) > 0.5:
                    # 超過50%為中文才翻譯
                    translated = translator.translate(response, dest='en')
                    return translated.text if hasattr(translated, "text") else response
                else:
                    translated = translator.translate(response, dest='en')
                    return translated.text if hasattr(translated, "text") else response
            except Exception:
                return response
        else:
            return response
    else:
        return response


user_input = st.chat_input("請用中文或英文提問你想查的股票（公司名或代碼）")
if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state["messages"].append({"role": "user", "content": user_input})

    lang = "zh" if detect(user_input) in ["zh-cn", "zh-tw"] else "en"
    ticker, company = extract_ticker(user_input)
    with st.chat_message("assistant"):
        with st.spinner("AI正在分析資料，請稍候..."):
            prompt = get_stock_prompt(ticker, company, GNEWS_API_KEY, lang, AV_API_KEY)
            model = "wangshenzhi/gemma2-9b-chinese-chat:latest" if lang == "zh" else "llama3:latest"
            response = llama3_ollama(prompt, model=model)
            response = auto_translate_response(response, lang)
            st.markdown(response)
            st.session_state["messages"].append({"role": "assistant", "content": response})
