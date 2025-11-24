import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- 1. Data Load Karna ---
print("Step 1: Data load kar rahe hain...")
# 'loan_data.csv' file load kiya
# loan_data.csv ke liye:
# 'r' lagana mat bhooliye taaki address sahi se read ho
df = pd.read_csv(r'C:\Users\Lataisha\Downloads\loan_data.csv')
# --- 2. Data Pre-processing (Categorical Features) ---
print("Step 2: Categorical data ko numbers mein badal rahe hain (One-Hot Encoding)...")
# 'purpose' column categorical hai, isko one-hot encode kiya (dummy variables banaye)
df = pd.get_dummies(df, columns=['purpose'], drop_first=True)

# --- 3. Features (X) aur Target (y) alag karna ---
# Target variable: 'not.fully.paid' (1=nahi chukaya, 0=chukaya)
X = df.drop('not.fully.paid', axis=1)
y = df['not.fully.paid']

# --- 4. Training aur Testing Data Split Karna ---
print("Step 3: Data ko training aur testing sets mein baant rahe hain...")
# Data ko 70% train aur 30% test mein baanta
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=101)

# --- 5. Model Train Karna (Random Forest) ---
print("Step 4: Random Forest Model ko train kar rahe hain...")
# 200 trees wala Random Forest model banaya
rfc = RandomForestClassifier(n_estimators=200, random_state=101)
rfc.fit(X_train, y_train)

# --- 6. Predictions aur Evaluation ---
print("Step 5: Test data par prediction kar rahe hain aur results check kar rahe hain...")
predictions = rfc.predict(X_test)

print("\n\n=== Classification Report ===")
print(classification_report(y_test, predictions))

print("\n\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, predictions))

# Human-like summary
print("\n--- Model Summary (Insaan ki tarah) ---")
print(f"Humne {rfc.n_estimators} chote-chote decision trees ka istemal karke 'not.fully.paid' predict kiya hai.")
print("Classification Report se pata chalta hai ki humara model 'loan chukane wale (0)' logo ko kaafi achhe se pehchaan leta hai.")
print("Lekin 'loan na chukane wale (1)' logo ko pehchanne mein thodi mushkil ho rahi hai, jiska F1-score kam hai. Isko behtar kiya ja sakta hai!")


#deep learning

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
# Line 1: Models ko import kiya
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# --- 1. Data Load aur Pre-processing ---
print("Step 1: YouTube data load kar rahe hain aur time series ke liye taiyyar kar rahe hain...")
# videostatsTopRecords.csv ke liye:
df_ts = pd.read_csv(r'C:\Users\Lataisha\Downloads\videostatsTopRecords.csv')

# Column names mein extra quotes hain, unhe hatao (columns ko saaf kiya)
df_ts.columns = df_ts.columns.str.replace('"', '')

# 'timestamp' column ko sahi format mein badla
df_ts['timestamp'] = pd.to_datetime(df_ts['timestamp'])

# Data ko timestamp ke hisaab se sort kiya
df_ts = df_ts.sort_values(by='timestamp')

# Hum ek hi video '0GLbwkfhYZk' ki views time series lenge
VIDEO_ID = '0GLbwkfhYZk'
video_data = df_ts[df_ts['ytvideoid'] == VIDEO_ID]
views = video_data['views'].values.astype(float) # Views ko float mein badla

# --- 2. Data Normalization ---
# Views data ko 0 aur 1 ke beech scale kiya (LSTM ke liye zaroori)
scaler = MinMaxScaler(feature_range=(0, 1))
views_scaled = scaler.fit_transform(views.reshape(-1, 1))

# --- 3. Sequence Banana (LSTM Lookback) ---
# Function jo time series data ko LSTM ke liye sequences (X, y) mein badalta hai
def create_sequences(data, look_back=10):
    X, y = [], []
    for i in range(len(data) - look_back):
        # Pichle 'look_back' time steps ko X banaya
        X.append(data[i:(i + look_back), 0])
        # Agle time step ko y (target) banaya
        y.append(data[i + look_back, 0])
    return np.array(X), np.array(y)

LOOK_BACK = 10 # Pichle 10 time steps ka data use karenge
X, y = create_sequences(views_scaled, LOOK_BACK)

# LSTM ko 3D input chahiye: [samples, time steps, features]
X = X.reshape(X.shape[0], X.shape[1], 1)

# --- 4. Train aur Test Split ---
# Data ko train aur test mein baanta (aakhri ke 20% test ke liye)
train_size = int(len(X) * 0.80)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# --- 5. LSTM Model Design aur Compile Karna ---
print("Step 2: Simple LSTM model design kar rahe hain...")
model = Sequential()
# Ek LSTM layer (50 units) daala, aur input shape set kiya
model.add(LSTM(50, activation='relu', input_shape=(LOOK_BACK, 1)))
# Output layer (1 unit, agla view predict karne ke liye)
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse') # Loss function: Mean Squared Error (MSE)

# --- 6. Model Train Karna ---
print("Step 3: Model ko train kar rahe hain...")
# Model ko train kiya (10 epochs ke liye, yaani 10 baar poora data dekha)
model.fit(X_train, y_train, epochs=10, batch_size=1, verbose=0)

# --- 7. Metric Analysis (Prediction) ---
print("Step 4: Predictions kar rahe hain...")
# Test set par predictions kiya
test_predictions_scaled = model.predict(X_test)

# Predictions ko wapas original views count mein badla
test_predictions = scaler.inverse_transform(test_predictions_scaled)
y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1))

# --- Results Plot Karna ---
print("Step 5: Predictions aur Real Views ko plot kar rahe hain...")
# Plots predictions versus actual views
plt.figure(figsize=(12, 6))
plt.plot(y_test_original, label='Asli Views (Original Views)', color='blue')
plt.plot(test_predictions, label='Predict Kiye Hue Views', color='red')
plt.title(f"Views Prediction for Video: {VIDEO_ID} (Test Data)")
plt.xlabel("Time Step")
plt.ylabel("Views Count (Original Scale)")
plt.legend()
plt.show() # 
print("\n--- Model Summary (Insaan ki tarah) ---")
print("Humne LSTM network ka use karke is video ke pichle 10 time steps (views) se agla view predict kiya hai.")
print("Agar plot 'asli views' ki line ke close hai, toh model theek kaam kar raha hai.")
print(f"Isko aur achha banane ke liye, aap 'LOOK_BACK' ki value, 'epochs' ya LSTM units ki sankhya badha sakte hain.")