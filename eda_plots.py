import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("engineered_features.csv")

sns.histplot(df["vibration"], bins=50)
plt.title("Vibration Sensor Distribution")
plt.savefig("eda_plots.png")
plt.close()
