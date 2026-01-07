import pandas as pd
import numpy as np

np.random.seed(42)

machines = 50
hours = 30 * 24
timestamps = pd.date_range("2025-01-01", periods=hours, freq="H")

rows = []

for machine in range(1, machines + 1):
    vibration = np.random.normal(30, 3, hours)
    temperature = np.random.normal(60, 5, hours)
    pressure = np.random.normal(110, 6, hours)
    failure = np.zeros(hours)

    failure_start = np.random.randint(400, 600)
    failure[failure_start:failure_start+24] = 1

    vibration[failure_start-24:failure_start] += np.linspace(2, 12, 24)
    temperature[failure_start-24:failure_start] += np.linspace(3, 15, 24)
    pressure[failure_start-24:failure_start] -= np.linspace(2, 10, 24)

    for i in range(hours):
        rows.append([
            timestamps[i], machine,
            vibration[i], temperature[i],
            pressure[i], failure[i]
        ])

df = pd.DataFrame(rows, columns=[
    "timestamp", "machine_id",
    "vibration", "temperature",
    "pressure", "failure"
])

df.to_csv("sensor_data.csv", index=False)
print("sensor_data.csv created successfully")
