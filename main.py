import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# Load dataset
data = pd.read_csv("train.csv")

print("Dataset Loaded ✅")
print(data.head())


# Features & Target
X = data.drop("price_range", axis=1)
y = data["price_range"]


# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# Accuracy
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))


# ===============================
# Manual Prediction
# ===============================
print("\nEnter mobile details:")

battery_power = int(input("Battery Power: "))
blue = int(input("Bluetooth (0/1): "))
clock_speed = float(input("Clock Speed: "))
dual_sim = int(input("Dual SIM (0/1): "))
fc = int(input("Front Camera: "))
four_g = int(input("4G (0/1): "))
int_memory = int(input("Internal Memory: "))
m_dep = float(input("Mobile Depth: "))
mobile_wt = int(input("Mobile Weight: "))
n_cores = int(input("CPU Cores: "))
pc = int(input("Primary Camera: "))
px_height = int(input("Pixel Height: "))
px_width = int(input("Pixel Width: "))
ram = int(input("RAM: "))
sc_h = int(input("Screen Height: "))
sc_w = int(input("Screen Width: "))
talk_time = int(input("Talk Time: "))
three_g = int(input("3G (0/1): "))
touch_screen = int(input("Touch Screen (0/1): "))
wifi = int(input("WiFi (0/1): "))


sample = np.array([[battery_power, blue, clock_speed, dual_sim, fc, four_g,
                    int_memory, m_dep, mobile_wt, n_cores, pc,
                    px_height, px_width, ram, sc_h, sc_w,
                    talk_time, three_g, touch_screen, wifi]])

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)[0]


# Output
print("\nResult:")

if prediction == 0:
    print("📱 Low Cost Mobile")
elif prediction == 1:
    print("📱 Medium Cost Mobile")
elif prediction == 2:
    print("📱 High Cost Mobile")
else:
    print("💰 Very High Cost Mobile")