# import pandas as pd
# import numpy as np
# import joblib
# import os

# os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# df = pd.read_csv("data/live_past.csv", parse_dates=["time"])
# print(f"✅ Live data loaded → {len(df)} rows")

# # Temperature lags
# df["temp_1h_ago"]    = df["temperature"].shift(1)
# df["temp_3h_ago"]    = df["temperature"].shift(3)
# df["temp_6h_ago"]    = df["temperature"].shift(6)
# df["temp_24h_ago"]   = df["temperature"].shift(24)

# # Humidity lags
# df["humidity_1h_ago"]  = df["humidity"].shift(1)
# df["humidity_6h_ago"]  = df["humidity"].shift(6)
# df["humidity_24h_ago"] = df["humidity"].shift(24)

# # Pressure lags
# df["pressure_1h_ago"]  = df["pressure"].shift(1)
# df["pressure_24h_ago"] = df["pressure"].shift(24)

# # Wind lags
# df["wind_1h_ago"]    = df["wind_speed"].shift(1)
# df["wind_3h_ago"]    = df["wind_speed"].shift(3)
# df["wind_24h_ago"]   = df["wind_speed"].shift(24)

# # Cloud lags
# df["cloud_1h_ago"]   = df["cloud_cover"].shift(1)
# df["cloud_6h_ago"]   = df["cloud_cover"].shift(6)
# df["cloud_24h_ago"]  = df["cloud_cover"].shift(24)

# # Dew lags
# df["dew_1h_ago"]     = df["dew_point"].shift(1)
# df["dew_6h_ago"]     = df["dew_point"].shift(6)
# df["dew_24h_ago"]    = df["dew_point"].shift(24)

# # Precipitation lags
# df["precip_1h_ago"]  = df["precipitation"].shift(1)
# df["precip_6h_ago"]  = df["precipitation"].shift(6)
# df["precip_24h_ago"] = df["precipitation"].shift(24)

# # Time features
# df["hour_sin"]  = np.sin(2 * np.pi * df["time"].dt.hour / 24)
# df["hour_cos"]  = np.cos(2 * np.pi * df["time"].dt.hour / 24)
# df["month_sin"] = np.sin(2 * np.pi * df["time"].dt.month / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["time"].dt.month / 12)
# df["day_sin"]   = np.sin(2 * np.pi * df["time"].dt.dayofweek / 7)
# df["day_cos"]   = np.cos(2 * np.pi * df["time"].dt.dayofweek / 7)

# df.dropna(inplace=True)
# df.reset_index(drop=True, inplace=True)
# print(f"✅ Features added → {len(df)} rows remaining")

# # Scale using same scaler
# scale_cols = [
#     "temperature", "humidity", "precipitation",
#     "pressure", "cloud_cover", "wind_speed", "dew_point",
#     "temp_1h_ago", "temp_3h_ago", "temp_6h_ago", "temp_24h_ago",
#     "humidity_1h_ago", "humidity_6h_ago", "humidity_24h_ago",
#     "pressure_1h_ago", "pressure_24h_ago",
#     "wind_1h_ago", "wind_3h_ago", "wind_24h_ago",
#     "cloud_1h_ago", "cloud_6h_ago", "cloud_24h_ago",
#     "dew_1h_ago", "dew_6h_ago", "dew_24h_ago",
#     "precip_1h_ago", "precip_6h_ago", "precip_24h_ago",
#     "hour_sin", "hour_cos", "month_sin", "month_cos",
#     "day_sin", "day_cos"
# ]

# scaler = joblib.load("models/scaler.pkl")
# df[scale_cols] = scaler.transform(df[scale_cols])
# print("✅ Scaled using training scaler")

# df.to_csv("data/live_ready.csv", index=False)
# print("✅ Saved → data/live_ready.csv")