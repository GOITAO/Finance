import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

WINDOW = 60

class AssetPredictor:
    def __init__(self, ticker):
        self.ticker = ticker
        self.model = None
        self.scaler_X = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.data = None

    def load_data(self):
        self.data = yf.download(self.ticker, start="2022-01-01", progress=False)
        self.data = self.data[['Open', 'High', 'Low', 'Close', 'Volume']]
        self.data.dropna(inplace=True)

    def train(self):
        self.load_data()

        X_raw = self.data[['Open','High','Low','Volume']].values
        y_raw = self.data['Close'].values.reshape(-1,1)

        X_scaled = self.scaler_X.fit_transform(X_raw)
        y_scaled = self.scaler_y.fit_transform(y_raw)

        X, y = [], []
        for i in range(WINDOW, len(X_scaled)):
            X.append(X_scaled[i-WINDOW:i])
            y.append(y_scaled[i])

        X, y = np.array(X), np.array(y)

        self.model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(WINDOW, 4)),
            LSTM(32),
            Dense(1)
        ])

        self.model.compile(optimizer="adam", loss="mse")
        self.model.fit(X, y, epochs=15, batch_size=32, verbose=0)

    def predict(self):
        if self.model is None:
            self.train()

        last_60 = self.data[['Open','High','Low','Volume']].values[-WINDOW:]
        last_60_scaled = self.scaler_X.transform(last_60)

        X_input = last_60_scaled.reshape(1, WINDOW, 4)
        pred_scaled = self.model.predict(X_input, verbose=0)
        pred_price = float(self.scaler_y.inverse_transform(pred_scaled)[0][0])

        price_today = float(self.data['Close'].iloc[-1])
        change_pct = ((pred_price - price_today) / price_today) * 100

        trend = (
            "HAUSSIER" if change_pct > 0.3 else
            "BAISSIER" if change_pct < -0.3 else
            "NEUTRE"
        )

        return {
            "price_today": round(price_today, 2),
            "price_tomorrow": round(pred_price, 2),
            "change_pct": round(change_pct, 2),
            "trend": trend
        }
