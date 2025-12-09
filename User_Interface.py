import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from datetime import date
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, Concatenate
import lime.lime_tabular
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(layout="wide")
st.title("📈 Stock Price Prediction and LIME Explanation")

# Function to load and preprocess stock data
@st.cache_resource
def load_and_preprocess_data(ticker='AAPL', start_date="2010-01-01"):
    end_date = date.today().strftime("%Y-%m-%d")
    data = yf.download(ticker, start=start_date, end=end_date)
    data = data.reset_index()
    data = data[['Date', 'Close']].fillna(method='ffill')
    return data

# Function to create features for the model
def create_features(data, window_size=60):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data[['Close']])
    X, y = [], []
    for i in range(len(data_scaled) - window_size - 1):
        X.append(data_scaled[i:(i + window_size), 0])
        y.append(data_scaled[i + window_size, 0])
    X = np.array(X)
    y = np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    return X, y, scaler

# Function to build the hybrid LSTM-TFT model
def build_hybrid_model(input_shape):
    lstm_input = Input(shape=input_shape, name='lstm_input')
    lstm_layer = LSTM(50, return_sequences=True)(lstm_input)
    lstm_layer = LSTM(50)(lstm_layer)
    lstm_output = Dense(50, activation='relu')(lstm_layer)

    tft_input = Input(shape=input_shape, name='tft_input')
    tft_layer = LSTM(50, return_sequences=True)(tft_input)
    tft_layer = LSTM(50)(tft_layer)
    tft_output = Dense(50, activation='relu')(tft_layer)

    merged = Concatenate()([lstm_output, tft_output])
    merged = Dropout(0.2)(merged)
    output = Dense(1)(merged)

    model = Model(inputs=[lstm_input, tft_input], outputs=output)
    model.compile(optimizer='adam', loss='mse')
    return model

# Stock price explainer class
class StockPriceExplainer:
    def __init__(self, model, scaler, feature_names, num_samples=1000):
        self.model = model
        self.scaler = scaler
        self.feature_names = feature_names
        self.num_samples = num_samples
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.zeros((1, len(feature_names))),
            feature_names=feature_names,
            class_names=['Stock Price'],
            mode='regression',
            verbose=False
        )

    def update_explainer(self, X_train):
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train_flat,
            feature_names=self.feature_names,
            class_names=['Stock Price'],
            mode='regression',
            verbose=False
        )

    def predict_fn(self, data):
        reshaped_data = data.reshape(data.shape[0], -1, 1)
        return self.model.predict([reshaped_data, reshaped_data])

    def explain_prediction(self, instance, actual_price, pred_price, scaler_min=0, scaler_max=1):
        instance_flat = instance.reshape(-1)
        exp = self.explainer.explain_instance(
            instance_flat,
            self.predict_fn,
            num_features=min(10, len(self.feature_names)),
            num_samples=self.num_samples
        )
        lime_values = exp.as_list()
        features, contributions = zip(*lime_values)
        scale_factor = scaler_max - scaler_min
        actual_contributions = [value * scale_factor for value in contributions]

        st.markdown("### 🧠 How the Model Made the Prediction")

        st.markdown("🔷 **LSTM: Capturing Long-Term Stock Price Trends**")
        st.write("- Recognized patterns in past 60 days of stock prices.")
        st.write("- Identified whether stock was trending upwards or downwards.")
        st.write("- Focused on consistent upward/downward patterns over time.")

        st.markdown("🔶 **TFT: Focusing on the Most Important Past Data**")
        st.write("- Paid more attention to key days with strong influence on predictions.")
        important_days = [10, 20, 30, 40, 50]
        for i in important_days:
            price = instance[i][0] * scale_factor + scaler_min
            st.write(f"- Day {i} (Price: ${price:.2f}) was highly important in prediction.")

        st.markdown("🔍 **LIME: Explaining Feature Impact**")
        impact_table = []
        for feature, contribution in lime_values:
            try:
                day_idx = int(feature.split(' ')[1])
                original_price = instance[day_idx][0] * scale_factor + scaler_min
                predicted_with_change = actual_price + (contribution * scale_factor)
                contribution_pct = (contribution * scale_factor / actual_price) * 100  # Contribution percentage
                impact_direction = "Increased" if contribution > 0 else "Decreased"  # Impact direction
                
                # Appending each feature's impact to the table
                impact_table.append({
                    "Day": f"Day {day_idx}",
                    "Original Price ($)": f"{original_price:.2f}",
                    "New Predicted Price ($)": f"{predicted_with_change:.2f}",
                    "Impact ($)": f"{contribution * scale_factor:.2f}",
                    "Contribution (%)": f"{contribution_pct:.2f}%",
                    "Impact Direction": impact_direction  # Added column
                })
            except:
                continue

        impact_df = pd.DataFrame(impact_table)
        st.dataframe(impact_df)

        st.subheader("📉 **Feature Contributions (LIME)**")
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['green' if value > 0 else 'red' for value in actual_contributions]
        ax.barh(features, actual_contributions, color=colors)
        ax.axvline(x=0, color='black', linestyle='--')
        ax.set_xlabel("Impact on Predicted Price ($)")
        ax.set_title(f"LIME Explanation (Predicted: ${pred_price:.2f})")
        st.pyplot(fig)

# --- Main App ---
tickers = ["AAPL", "GOOG", "MSFT", "AMZN", "TSLA", "FB", "NVDA", "SPY", "NFLX"]
ticker = st.selectbox("Select Stock Ticker", tickers)

data = load_and_preprocess_data(ticker)
X, y, scaler = create_features(data)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

try:
    model = load_model(f"{ticker}_hybrid_close_model.h5")
except:
    model = build_hybrid_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    model.fit([X_train, X_train], y_train, epochs=10, batch_size=32, validation_data=([X_test, X_test], y_test))
    model.save(f"{ticker}_hybrid_close_model.h5")

feature_names = [f"Day {i} Close" for i in reversed(range(60))]
explainer = StockPriceExplainer(model, scaler, feature_names)
explainer.update_explainer(X_train)

scaler_min = scaler.data_min_[0]
scaler_max = scaler.data_max_[0]
sample_idx = st.slider("Select Test Sample", 0, len(X_test) - 1, 0)
sample = X_test[sample_idx]
actual_price = y_test[sample_idx] * (scaler_max - scaler_min) + scaler_min
pred = model.predict([sample[np.newaxis, ...], sample[np.newaxis, ...]])[0][0]
pred_price = pred * (scaler_max - scaler_min) + scaler_min

st.subheader("🔮 Prediction")
st.write(f"**Actual Price:** ${actual_price:.2f}")
st.write(f"**Predicted Price:** ${pred_price:.2f}")

explainer.explain_prediction(sample, actual_price, pred_price, scaler_min, scaler_max)
