import pandas as pd
import numpy as np
import pickle

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    LSTM,
    Bidirectional
)

# Load Dataset
df = pd.read_csv("data/stock_data.csv")

close_data = df["Close"].values.reshape(-1,1)

# Scaling
scaler = MinMaxScaler(feature_range=(0,1))
scaled = scaler.fit_transform(close_data)

with open("models/scaler.pkl","wb") as f:
    pickle.dump(scaler,f)

# Create Sequences
X = []
y = []

window = 60

for i in range(window,len(scaled)):
    X.append(scaled[i-window:i,0])
    y.append(scaled[i,0])

X = np.array(X)
y = np.array(y)

X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

# BiLSTM Model
model = Sequential()

model.add(
    Bidirectional(
        LSTM(
            128,
            return_sequences=True
        ),
        input_shape=(60,1)
    )
)

model.add(Dropout(0.2))

model.add(
    Bidirectional(
        LSTM(64)
    )
)

model.add(Dropout(0.2))

model.add(Dense(32,activation="relu"))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

model.summary()

model.fit(
    X,
    y,
    epochs=20,
    batch_size=32
)

model.save(
    "models/bilstm_model.h5"
)

print("Model Saved")