import streamlit as st
import numpy as np
import pandas as pd
import pickle

import plotly.graph_objects as go
import plotly.express as px

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="AI Stock Forecasting",
    page_icon="📈",
    layout="wide"
)

# Load Assets
model = load_model(
    "models/bilstm_model.h5",
    compile=False
)

with open(
    "models/scaler.pkl",
    "rb"
) as f:
    scaler = pickle.load(f)

# Sidebar
with st.sidebar:

    st.title("📊 AI Finance")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Prediction",
            "Analytics"
        ]
    )

# Dashboard
if page == "Dashboard":

    st.title(
        "📈 Bidirectional LSTM Stock Forecasting System"
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric("Model","BiLSTM")
    c2.metric("Framework","TensorFlow")
    c3.metric("Forecast","Next Day")
    c4.metric("Status","Active")

    chart_data = np.random.normal(
        100,
        15,
        200
    )

    fig = px.line(
        y=chart_data,
        title="Market Trend Simulation"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# Prediction
elif page == "Prediction":

    st.title(
        "🔮 Stock Prediction"
    )

    file = st.file_uploader(
        "Upload Stock CSV",
        type=["csv"]
    )

    if file:

        df = pd.read_csv(file)

        st.dataframe(
            df.head()
        )

        close_prices = (
            df["Close"]
            .values
            .reshape(-1,1)
        )

        scaled = scaler.transform(
            close_prices
        )

        last_60 = scaled[-60:]

        X_test = np.array(
            [last_60]
        )

        prediction = model.predict(
            X_test,
            verbose=0
        )

        predicted_price = float(
            scaler.inverse_transform(
                prediction
            )[0][0]
        )

        current_price = float(
            close_prices[-1][0]
        )

        st.metric(
            "Current Price",
            f"${current_price:.2f}"
        )

        st.metric(
            "Predicted Price",
            f"${predicted_price:.2f}"
        )

        change = (
            (predicted_price-current_price)
            /
            current_price
        )*100

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=change,
                title={
                    "text":"Expected Change %"
                },
                gauge={
                    "axis":{
                        "range":[-20,20]
                    }
                }
            )
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                y=df["Close"],
                mode="lines",
                name="Historical"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[len(df)-1,len(df)],
                y=[
                    current_price,
                    predicted_price
                ],
                mode="lines+markers",
                name="Forecast"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if predicted_price > current_price:

            st.success(
                "📈 Bullish Market Trend"
            )

        else:

            st.error(
                "📉 Bearish Market Trend"
            )

# Analytics
else:

    st.title(
        "📊 Market Analytics"
    )

    fig1 = px.histogram(
        np.random.normal(
            100,
            20,
            300
        ),
        nbins=30,
        title="Price Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    fig2 = px.scatter(
        x=np.random.randint(
            1,
            100,
            100
        ),
        y=np.random.randint(
            1,
            100,
            100
        ),
        title="Volume vs Price"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )