import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("engineered_features.csv")

sample = df[df["machine_id"] == 1].tail(200)

plt.plot(sample["vibration"], label="Vibration")
plt.plot(sample["vibration_ema_12h"], label="EMA 12h")
plt.legend()
plt.title("Pre-Failure Trend Pattern")
plt.savefig("rolling_trend_sample.png")
plt.close()
