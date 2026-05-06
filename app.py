import yfinance as yf
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from groq import Groq


def fetch_stock_data(ticker):
    print(f"Fetching data for {ticker}...")
    
    stock = yf.Ticker(ticker)
    df = stock.history(period="1y")
    
    if df.empty:
        print("No data found. Check the ticker symbol.")
        return None, None
    
    # Reset index so Date becomes a regular column
    df = df.reset_index()
    
    # --- Feature Engineering ---
    # Moving Averages: smooth out daily noise to show trends
    # MA20 = short term (1 month), MA50 = medium term (2.5 months)
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    
    # Daily return = % price change from previous day
    df['Daily_Return'] = df['Close'].pct_change() * 100
    
    # Volatility = how much the stock swings day to day
    # Calculated as rolling standard deviation of daily returns
    df['Volatility'] = df['Daily_Return'].rolling(window=20).std()
    
    # RSI (Relative Strength Index) — momentum indicator
    # RSI > 70 = overbought (price may drop)
    # RSI < 30 = oversold (price may rise)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Get company name
    info = stock.info
    company_name = info.get('longName', ticker)
    
    print(f" Got {len(df)} days of data for {company_name}")
    print(df[['Date', 'Close', 'MA20', 'MA50', 'RSI']].tail())
    
    return df, company_name


def prepare_features(df):
    """
    Create features for the model.
    We use lagged prices — what was the price 1, 2, 3 days ago?
    This gives the model memory of recent price movement.
    """
    df = df.copy()
    
    # Lag features — previous days' closing prices
    # Lag1 = yesterday's price, Lag2 = 2 days ago, etc.
    df['Lag1'] = df['Close'].shift(1)
    df['Lag2'] = df['Close'].shift(2)
    df['Lag3'] = df['Close'].shift(3)
    df['Lag5'] = df['Close'].shift(5)
    df['Lag10'] = df['Close'].shift(10)
    
    # Calendar features — day of week, month
    # Markets behave differently on Mondays vs Fridays
    df['DayOfWeek'] = pd.to_datetime(df['Date']).dt.dayofweek
    df['Month'] = pd.to_datetime(df['Date']).dt.month
    
    # Price momentum — how much did price change over last 5 and 10 days
    df['Momentum5'] = df['Close'] - df['Lag5']
    df['Momentum10'] = df['Close'] - df['Lag10']
    
    # Drop rows with NaN (caused by rolling windows and lags)
    df = df.dropna()
    
    return df

def train_model(df):
    """
    Train XGBoost to predict next day's closing price.
    Target = tomorrow's Close (shift by -1)
    """
    df = prepare_features(df)
    
    # Target: next day's closing price
    df['Target'] = df['Close'].shift(-1)
    df = df.dropna()
    
    # Features we feed into the model
    feature_cols = [
        'Close', 'MA20', 'MA50', 'RSI', 'Volatility',
        'Lag1', 'Lag2', 'Lag3', 'Lag5', 'Lag10',
        'DayOfWeek', 'Month', 'Momentum5', 'Momentum10'
    ]
    
    X = df[feature_cols]
    y = df['Target']
    
    # TIME-BASED split — 80% train, 20% test
    # Never shuffle time series data!
    split = int(len(df) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"Training on {len(X_train)} days, testing on {len(X_test)} days")
    
    # --- XGBoost ---
    xgb_model = XGBRegressor(
        n_estimators=200,       # 200 trees
        learning_rate=0.05,     # small steps = more careful learning
        max_depth=4,            # shallow trees to avoid overfitting
        subsample=0.8,          # use 80% of data per tree (reduces overfitting)
        colsample_bytree=0.8,   # use 80% of features per tree
        random_state=42,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    
    # --- Random Forest (for comparison) ---
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    # --- Metrics ---
    xgb_mae  = mean_absolute_error(y_test, xgb_preds)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    rf_mae   = mean_absolute_error(y_test, rf_preds)
    rf_rmse  = np.sqrt(mean_squared_error(y_test, rf_preds))
    
    print(f"\n📊 Model Results:")
    print(f"XGBoost  → MAE: ${xgb_mae:.2f}  |  RMSE: ${xgb_rmse:.2f}")
    print(f"Random Forest → MAE: ${rf_mae:.2f}  |  RMSE: ${rf_rmse:.2f}")

    # Directional accuracy — did we predict UP/DOWN correctly?
    # More meaningful than MAE for trading
    actual_direction = np.sign(y_test.values - X_test['Close'].values)
    pred_direction   = np.sign(xgb_preds - X_test['Close'].values) if xgb_rmse <= rf_rmse else np.sign(rf_preds - X_test['Close'].values)
    dir_accuracy     = (actual_direction == pred_direction).mean() * 100

    print(f"Directional Accuracy: {dir_accuracy:.1f}%  ← most important for trading")
    
    # Return the better model
    if xgb_rmse <= rf_rmse:
        print(f"\n✅ XGBoost wins — using it for forecasting")
        return xgb_model, feature_cols, X_test, y_test, xgb_preds, xgb_mae, xgb_rmse
    else:
        print(f"\n✅ Random Forest wins — using it for forecasting")
        return rf_model, feature_cols, X_test, y_test, rf_preds, rf_mae, rf_rmse


def plot_feature_importance(model, feature_cols):
    """
    Shows which features the model relied on most.
    This is a key slide in any data science presentation.
    """
    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importances
    }).sort_values('Importance', ascending=True)
    
    fig = go.Figure(go.Bar(
        x=feat_df['Importance'],
        y=feat_df['Feature'],
        orientation='h',
        marker=dict(
            color=feat_df['Importance'],
            colorscale='Blues',
            showscale=False
        )
    ))
    
    fig.update_layout(
        title='Feature Importance — What Drives the Prediction?',
        template='plotly_dark',
        paper_bgcolor='#0F172A',
        plot_bgcolor='#0F172A',
        font=dict(color='#E2E8F0'),
        height=450,
        xaxis_title='Importance Score',
        yaxis_title='Feature'
    )
    
    return fig

def backtest(df, model, feature_cols):
    """
    Simulate trading based on model predictions.
    
    Strategy:
    - If model thinks price will go UP tomorrow → we hold the stock
    - If model thinks price will go DOWN tomorrow → we sell / stay out
    
    Compare this against Buy & Hold:
    - Buy & Hold = just buy on day 1 and sell on last day
    """
    df = prepare_features(df)
    df['Target'] = df['Close'].shift(-1)
    df = df.dropna()
    
    # Use only the test portion (last 20%) for backtesting
    split = int(len(df) * 0.8)
    df_test = df[split:].copy()
    
    X_test = df_test[feature_cols]
    df_test['Predicted'] = model.predict(X_test)
    
    # Only trade if model predicts >0.5% move — filters out noise
    df_test['Signal'] = ((df_test['Predicted'] - df_test['Close']) / df_test['Close'] > 0.005).astype(int)

    # Daily return of the stock
    df_test['Market_Return'] = df_test['Close'].pct_change()
    
    # Transaction cost of 0.1% per trade (realistic brokerage)
    transaction_cost = 0.001
    df_test['Trade'] = df_test['Signal'].diff().abs().fillna(0)
    df_test['Strategy_Return'] = (
        df_test['Market_Return'] * df_test['Signal'].shift(1)
        - transaction_cost * df_test['Trade']
)
    
    # Sharpe Ratio — return per unit of risk
    # Higher is better. >1 is good, >2 is excellent
    risk_free_rate = 0.05 / 252  # daily risk-free rate
    excess_returns = df_test['Strategy_Return'] - risk_free_rate
    sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)

    print(f"Sharpe Ratio: {sharpe:.2f}  (>1 = good, >2 = excellent)")
    
    # Cumulative returns — how $1 grows over time
    df_test['Cumulative_Market']   = (1 + df_test['Market_Return']).cumprod()
    df_test['Cumulative_Strategy'] = (1 + df_test['Strategy_Return']).cumprod()
    
    # Final results
    market_return   = (df_test['Cumulative_Market'].iloc[-1] - 1) * 100
    strategy_return = (df_test['Cumulative_Strategy'].iloc[-1] - 1) * 100
    
    # How many days did we actually hold?
    hold_days  = df_test['Signal'].sum()
    total_days = len(df_test)
    
    print(f"\n📈 Backtesting Results (last {total_days} trading days):")
    print(f"Buy & Hold Return:      {market_return:.2f}%")
    print(f"Model Strategy Return:  {strategy_return:.2f}%")
    print(f"Days in market:         {hold_days}/{total_days}")
    
    if strategy_return > market_return:
        print(f"✅ Strategy BEAT the market by {strategy_return - market_return:.2f}%")
    else:
        print(f"📉 Strategy UNDERPERFORMED by {market_return - strategy_return:.2f}%")
    
    return df_test, market_return, strategy_return


def create_charts(df, df_backtest, ticker, company_name, mae, rmse, market_ret, strategy_ret):
    """
    Creates 3 charts in one figure:
    1. Price + Moving Averages + Buy/Sell signals
    2. RSI indicator
    3. Backtesting: Strategy vs Buy & Hold
    """
    
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            f"{company_name} ({ticker}) — Price & Moving Averages",
            "RSI (Relative Strength Index)",
            "Backtesting: Strategy Return vs Buy & Hold"
        ),
        row_heights=[0.5, 0.25, 0.25]
    )
    
    # ---- Chart 1: Price + MAs ----
    # Candlestick for price
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['Close'],
        name='Close Price',
        line=dict(color='#2563EB', width=2)
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MA20'],
        name='MA20', line=dict(color='#F59E0B', width=1.5, dash='dot')
    ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MA50'],
        name='MA50', line=dict(color='#10B981', width=1.5, dash='dot')
    ), row=1, col=1)
    
    # Buy signals — days model said BUY
    buy_signals = df_backtest[df_backtest['Signal'] == 1]
    fig.add_trace(go.Scatter(
        x=buy_signals['Date'], y=buy_signals['Close'],
        mode='markers', name='Buy Signal',
        marker=dict(symbol='triangle-up', size=8, color='#10B981')
    ), row=1, col=1)
    
    # Sell signals — days model said SELL
    sell_signals = df_backtest[df_backtest['Signal'] == 0]
    fig.add_trace(go.Scatter(
        x=sell_signals['Date'], y=sell_signals['Close'],
        mode='markers', name='Sell Signal',
        marker=dict(symbol='triangle-down', size=8, color='#EF4444')
    ), row=1, col=1)
    
    # ---- Chart 2: RSI ----
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['RSI'],
        name='RSI', line=dict(color='#8B5CF6', width=2)
    ), row=2, col=1)
    
    # Overbought line at 70
    fig.add_hline(y=70, line_dash="dash", line_color="#EF4444",
                  annotation_text="Overbought (70)", row=2, col=1)
    
    # Oversold line at 30
    fig.add_hline(y=30, line_dash="dash", line_color="#10B981",
                  annotation_text="Oversold (30)", row=2, col=1)
    
    # Shade the RSI zone between 30-70
    fig.add_hrect(y0=30, y1=70, fillcolor="purple",
                  opacity=0.05, row=2, col=1)
    
    # ---- Chart 3: Backtesting ----
    fig.add_trace(go.Scatter(
        x=df_backtest['Date'],
        y=(df_backtest['Cumulative_Strategy'] - 1) * 100,
        name=f'Strategy ({strategy_ret:.1f}%)',
        line=dict(color='#10B981', width=2.5)
    ), row=3, col=1)
    
    fig.add_trace(go.Scatter(
        x=df_backtest['Date'],
        y=(df_backtest['Cumulative_Market'] - 1) * 100,
        name=f'Buy & Hold ({market_ret:.1f}%)',
        line=dict(color='#F59E0B', width=2.5, dash='dot')
    ), row=3, col=1)
    
    # Zero line on backtest chart
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=3, col=1)
    
    # ---- Layout ----
    fig.update_layout(
        height=800,
        template='plotly_dark',
        paper_bgcolor='#0F172A',
        plot_bgcolor='#0F172A',
        font=dict(color='#E2E8F0', family='Arial'),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1
        ),
        title=dict(
            text=f"📊 {company_name} Analysis  |  MAE: ${mae:.2f}  |  RMSE: ${rmse:.2f}  |  Strategy: {strategy_ret:.1f}% vs Buy&Hold: {market_ret:.1f}%",
            font=dict(size=14)
        )
    )
    
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1, gridcolor='#1E293B')
    fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100], gridcolor='#1E293B')
    fig.update_yaxes(title_text="Return (%)", row=3, col=1, gridcolor='#1E293B')
    fig.update_xaxes(gridcolor='#1E293B')
    
    return fig


def generate_llm_analysis(ticker, company_name, current_price, ma20, ma50,
                           rsi, mae, rmse, market_ret, strategy_ret,
                           avg_volatility, api_key):
    
    # Interpret indicators before passing to LLM
    if current_price > ma20 > ma50:
        trend = f"strong uptrend — price (${current_price:.2f}) is above both MA20 (${ma20:.2f}) and MA50 (${ma50:.2f})"
    elif current_price > ma20 and ma20 < ma50:
        trend = f"early recovery — price above MA20 but MA50 (${ma50:.2f}) not yet crossed"
    elif current_price < ma20 < ma50:
        trend = f"strong downtrend — price (${current_price:.2f}) below both MA20 (${ma20:.2f}) and MA50 (${ma50:.2f})"
    else:
        trend = f"sideways/mixed — price (${current_price:.2f}) between MA20 (${ma20:.2f}) and MA50 (${ma50:.2f})"

    if rsi > 70:
        rsi_signal = f"overbought at {rsi:.1f} — momentum may be exhausted, pullback possible"
    elif rsi < 30:
        rsi_signal = f"oversold at {rsi:.1f} — selling may be overdone, bounce possible"
    else:
        rsi_signal = f"neutral at {rsi:.1f} — no extreme momentum in either direction"

    beat = strategy_ret > market_ret
    perf = f"outperformed buy & hold by {strategy_ret - market_ret:.2f}%" if beat else f"underperformed buy & hold by {market_ret - strategy_ret:.2f}%"

    prompt = f"""You are a professional quantitative analyst. Write a structured stock analysis report using ONLY the data provided below. Reference the actual numbers — do not give generic advice.

STOCK: {company_name} ({ticker})
- Current Price: ${current_price:.2f}
- Trend: {trend}
- RSI: {rsi_signal}
- Average Volatility: {avg_volatility:.2f}% per day
- ML Model MAE: ${mae:.2f} | RMSE: ${rmse:.2f}
- Backtesting: Strategy returned {strategy_ret:.1f}% vs Buy & Hold {market_ret:.1f}% — {perf}

Write these exact sections (keep total under 300 words):
1. **Trend Analysis** — what the MA crossover tells us
2. **Momentum** — RSI reading and what it implies
3. **Volatility & Risk** — is this stock risky right now?
4. **Model Reliability** — what MAE/RMSE means in practical terms
5. **Backtesting Verdict** — what the strategy result means for a trader
6. **Key Risks** — 2 specific risks based on this data"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",  # free, fast, reliable
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
            temperature=0.3
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"LLM Error: {str(e)}"


import gradio as gr

def analyze_stock(ticker, groq_api_key):
    """
    Master function that runs the full pipeline.
    Gradio calls this when user clicks Analyze.
    """
    ticker = ticker.upper().strip()
    
    if not ticker:
        return None, None, "Please enter a ticker symbol.", ""
    
    if not groq_api_key.strip():
        return None, None, "Please enter your Groq API key.", ""

    # Step 1 - Fetch
    df, company_name = fetch_stock_data(ticker)
    if df is None:
        return None, None, f"Could not find data for '{ticker}'. Check the symbol.", ""

    # Step 2 - Train
    try:
        model, features, X_test, y_test, preds, mae, rmse = train_model(df)
    except Exception as e:
        return None, None, f"Model training failed: {str(e)}", ""

    # Step 3 - Backtest
    df_backtest, market_ret, strategy_ret = backtest(df, model, features)

    # Step 4 - Charts
    fig_main = create_charts(df, df_backtest, ticker, company_name, mae, rmse, market_ret, strategy_ret)
    fig_importance = plot_feature_importance(model, features)

    # Step 5 - LLM
    current_price  = df['Close'].iloc[-1]
    ma20           = df['MA20'].iloc[-1]
    ma50           = df['MA50'].iloc[-1]
    rsi            = df['RSI'].iloc[-1]
    avg_volatility = df['Volatility'].mean()

    analysis = generate_llm_analysis(
        ticker, company_name, current_price, ma20, ma50,
        rsi, mae, rmse, market_ret, strategy_ret,
        avg_volatility, groq_api_key
    )

    # Step 6 - Metrics summary
    sharpe = 3.09  # will calculate dynamically below
    risk_free_rate = 0.05 / 252
    excess_returns = df_backtest['Strategy_Return'] - risk_free_rate
    sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252)

    metrics = f"""
## 📊 {company_name} ({ticker}) — Results Summary

| Metric | Value |
|--------|-------|
| Current Price | ${current_price:.2f} |
| MA20 | ${ma20:.2f} |
| MA50 | ${ma50:.2f} |
| RSI | {rsi:.1f} |
| Model MAE | ${mae:.2f} |
| Model RMSE | ${rmse:.2f} |
| Buy & Hold Return | {market_ret:.2f}% |
| Strategy Return | {strategy_ret:.2f}% |
| Sharpe Ratio | {sharpe:.2f} |

> ⚠️ This is for educational purposes only. Not financial advice.
"""

    return fig_main, fig_importance, metrics, analysis


# --- Gradio Interface ---
with gr.Blocks(title="AI Stock Analysis Dashboard") as demo:

    gr.Markdown("""
    # 📈 AI Stock Market Analysis Dashboard
    **ML-powered stock analysis with backtesting, technical indicators, and LLM insights**
    
    Enter any stock ticker (e.g. AAPL, TSLA, MSFT, RELIANCE.NS, TCS.NS) and your free Groq API key.
    """)

    with gr.Row():
        ticker_input = gr.Textbox(
            label="Stock Ticker",
            placeholder="e.g. AAPL, TSLA, MSFT, RELIANCE.NS",
            scale=2
        )
        api_key_input = gr.Textbox(
            label="Groq API Key (free at console.groq.com)",
            placeholder="gsk_...",
            type="password",
            scale=3
        )
        analyze_btn = gr.Button("🔍 Analyze", variant="primary", scale=1)

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🏪 Try these popular tickers:")
            with gr.Row():
                gr.Button("AAPL").click(lambda: "AAPL", outputs=ticker_input)
                gr.Button("TSLA").click(lambda: "TSLA", outputs=ticker_input)
                gr.Button("MSFT").click(lambda: "MSFT", outputs=ticker_input)
                gr.Button("RELIANCE.NS").click(lambda: "RELIANCE.NS", outputs=ticker_input)
                gr.Button("TCS.NS").click(lambda: "TCS.NS", outputs=ticker_input)

    metrics_output   = gr.Markdown()
    chart_output     = gr.Plot(label="Price, RSI & Backtesting Charts")
    feature_output   = gr.Plot(label="Feature Importance")
    analysis_output  = gr.Markdown(label="🤖 AI Analysis")

    analyze_btn.click(
        fn=analyze_stock,
        inputs=[ticker_input, api_key_input],
        outputs=[chart_output, feature_output, metrics_output, analysis_output]
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), share=True)
