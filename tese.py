
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
# If running locally, list files from the project 'voice_data' folder instead of Kaggle input
data_root = os.path.join(os.getcwd(), 'voice_data')
for dirname, _, filenames in os.walk(data_root):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session
# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
# If running locally, list files from the project 'voice_data' folder instead of Kaggle input
data_root = os.path.join(os.getcwd(), 'voice_data')
for dirname, _, filenames in os.walk(data_root):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session# loading the data from csv file to a Pandas DataFrame
parkinsons_data = pd.read_csv('C:/Users/Tejas detroja/OneDrive/Desktop/minor project/voice_data/parkinsons.data')# printing the first 5 rows of the dataframe
parkinsons_data.head()
parkinsons_data.shape
parkinsons_data.info()
# checking for missing values in each column
parkinsons_data.isnull().sum()
parkinsons_data.describe()
# distribution of target variable
parkinsons_data['status'].value_counts()

# 1-> parkinson's positive
# 2-> healthy
parkinsons_data.select_dtypes(include='number').groupby('status').mean()
# Seperating features and target
X= parkinsons_data.drop(columns=['name','status'],axis=1)
Y=parkinsons_data['status']
X
Y
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
print(X.shape, X_train.shape, X_test.shape)
#Data Standardization
scaler= StandardScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)

X_test = scaler.transform(X_test)
print(X_train)
model = svm.SVC(kernel='linear')
model.fit(X_train, Y_train)
# accuracy score on training data
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, X_train_prediction)
print('Accuracy score of training data : ', training_data_accuracy)
# accuracy score on training data
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(Y_test, X_test_prediction)
print('Accuracy score of test data : ', test_data_accuracy)
input_data = (197.07600,206.89600,192.05500,0.00289,0.00001,0.00166,0.00168,0.00498,0.01098,0.09700,0.00563,0.00680,0.00802,0.01689,0.00339,26.77500,0.422229,0.741367,-7.348300,0.177551,1.743867,0.085569)

# changing input data to a numpy array
input_data_as_numpy_array = np.asarray(input_data)

# reshape the numpy array
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

# standardize the data
std_data = scaler.transform(input_data_reshaped)

prediction = model.predict(std_data)
print(prediction)


if (prediction[0] == 0):
  print("The Person does not have Parkinsons Disease")

else:
  print("The Person has Parkinsons")
  # --- Predict from a .wav audio file ---
# This cell defines a feature extractor for a single .wav file, maps
# scales them using the fitted 'scaler' and predicts using 'model'.

try:
    import librosa
except Exception as e:
    print("librosa not installed. To enable .wav extraction run:")
    print("pip install librosa soundfile")

import numpy as np
import pandas as pd
import os

def extract_features_wav(wav_path, sr=22050):
    """Compute an approximate set of features from a .wav file and
    return a DataFrame with columns matching X (the training features).
    The values are approximations (jitter/shimmer proxies) suitable for
    a quick demonstration."""
    y, sr = librosa.load(wav_path, sr=sr)

    # Fundamental frequency (f0) estimates using librosa.yin (robust for voiced speech)
    try:
        f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr, frame_length=2048)[::1]
        f0 = f0[(~np.isnan(f0)) & (f0>0)]
    except Exception:
        f0 = np.array([])

    f0_mean = float(np.mean(f0)) if f0.size>0 else 0.0
    f0_std = float(np.std(f0)) if f0.size>0 else 0.0
    f0_max = float(np.max(f0)) if f0.size>0 else 0.0
    f0_min = float(np.min(f0)) if f0.size>0 else 0.0

    # Jitter proxy: relative mean absolute successive difference of f0
    if f0.size>1 and f0_mean>0:
        jitter_local = float(np.mean(np.abs(np.diff(f0))) / (f0_mean + 1e-8))
    else:
        jitter_local = 0.0

    # Shimmer proxy: relative mean absolute successive diff of short-term RMS
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    if rms.size>1:
        shimmer = float(np.mean(np.abs(np.diff(rms))) / (np.mean(rms) + 1e-8))
    else:
        shimmer = 0.0

    # Harmonic-to-noise ratio (HNR) proxy using HPS S separation
    try:
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        rms_h = np.sqrt(np.mean(y_harmonic**2) + 1e-12)
        rms_p = np.sqrt(np.mean(y_percussive**2) + 1e-12)
        hnr = float(10.0 * np.log10((rms_h**2) / (rms_p**2 + 1e-12) + 1e-12))
    except Exception:
        hnr = 0.0

    # Spectral features as proxies for a few dataset measures
    cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    bw = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)

    # Build a feature vector mapped to the same column names as X (defined earlier)
    cols = list(X.columns)  # X is created earlier in the notebook
    feat = dict.fromkeys(cols, 0.0)

    # Map computed proxies to common Parkinsons dataset feature names
    for c in cols:
        if c == 'MDVP:Fo(Hz)':
            feat[c] = f0_mean
        elif c == 'MDVP:Fhi(Hz)':
            feat[c] = f0_max
        elif c == 'MDVP:Flo(Hz)':
            feat[c] = f0_min
        elif 'Jitter' in c or c.lower().startswith('mdvp:jitter'):
            feat[c] = jitter_local * 100.0  # percent-scale proxy
        elif 'Shimmer' in c or c.lower().startswith('mdvp:shimmer'):
            feat[c] = shimmer * 100.0
        elif c == 'HNR':
            feat[c] = hnr
        elif c == 'NHR':
            # noise-to-harmonic approx: percussive / harmonic energy
            feat[c] = float(np.sqrt(np.mean(y_percussive**2)+1e-12) / (np.sqrt(np.mean(y_harmonic**2)+1e-12) + 1e-12)) if 'y_percussive' in locals() else 0.0
        elif c == 'RPDE':
            feat[c] = flat
        elif c == 'D2':
            feat[c] = bw
        elif c == 'DFA':
            feat[c] = zcr
        elif c == 'spread1':
            feat[c] = float(mfcc_means[0])
        elif c == 'spread2':
            feat[c] = float(mfcc_means[1]) if len(mfcc_means)>1 else 0.0
        elif c == 'PPE':
            feat[c] = float(np.mean(np.abs(mfcc_means)))
        else:
            # leave other features as 0.0 (or add more proxies here)
            feat[c] = feat.get(c, 0.0)

    df_feat = pd.DataFrame([feat], columns=cols)
    return df_feat

# Example usage: pick a .wav file from voice_data/ (replace with your file)
example_wav = os.path.join(os.getcwd(), 'voice_data', 'DL8.wav')  # replace with real filename
if os.path.exists(example_wav):
    df_f = extract_features_wav(example_wav)
    X_wav = scaler.transform(df_f)
    pred = model.predict(X_wav)
    print('Prediction (0=healthy, 1=Parkinsons):', pred[0])
    if pred[0] == 0:
        print('The person does NOT have Parkinsons (prediction).')
    else:
        print('The person HAS Parkinsons (prediction).')
else:
    print("No example.wav found in voice_data/. To test, place a .wav file at:")
    print(example_wav)
    print("Or call extract_features_wav(<path_to_wav>) and then run scaler/model predict.")
    # ==============================================
# Parkinson's Detection from Voice Audio
# ==============================================

import pandas as pd
import numpy as np
import parselmouth
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1️⃣ Feature Extraction Function
# -----------------------------
def extract_audio_features(audio_path):
    try:
        sound = parselmouth.Sound(audio_path)
        pitch = sound.to_pitch()
        f0_values = pitch.selected_array['frequency']
        f0_values = f0_values[f0_values > 0]
        f0_mean = np.mean(f0_values)
        f0_max = np.max(f0_values)
        f0_min = np.min(f0_values)

        pointProcess = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 500)
        jitter_local = parselmouth.praat.call([sound, pointProcess], "Get jitter (local)", 0, 0, 75, 500, 1.3)
        shimmer_local = parselmouth.praat.call([sound, pointProcess], "Get shimmer (local)", 0, 0, 75, 500, 1.3)
        hnr = parselmouth.praat.call(sound, "Get harmonics-to-noise ratio", 0, 0)

        y, sr = librosa.load(audio_path, sr=None)
        rpde = np.std(y)/np.mean(np.abs(y)+1e-6)
        d2 = np.mean(np.abs(np.diff(y)))
        dfa = np.std(y)/np.mean(np.abs(y)+1e-6)
        spread1 = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)) - np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        spread2 = np.mean(librosa.onset.onset_strength(y=y, sr=sr))
        ppe = np.std(f0_values)/np.mean(f0_values)

        features = [f0_mean, f0_max, f0_min, jitter_local*100, shimmer_local, hnr,
                    rpde, d2, dfa, spread1, spread2, ppe]
        return np.array(features).reshape(1,-1)
    except Exception as e:
        print("Error extracting features:", e)
        return None

# -----------------------------
# 2️⃣ Train Model (if not already saved)
# -----------------------------
dataset_path = "C:/Users/Tejas detroja/OneDrive/Desktop/minor project/voice_data/parkinsons.data"  # your CSV file
df = pd.read_csv(dataset_path)

X = df.drop(['name','status'], axis=1)
y = df['status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and scaler
joblib.dump(model, "parkinson_voice_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model trained and saved.")

# -----------------------------
# 3️⃣ Predict New Audio
# -----------------------------
audio_file = input("Enter path to audio file (wav/mp3): ")

features = extract_audio_features(audio_file)
if features is not None:
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    probability = model.predict_proba(features_scaled)[0][1]

    if prediction[0] == 1:
        print(f"✅ Prediction: Parkinson's Disease (Confidence: {probability:.2f})")
    else:
        print(f"✅ Prediction: Healthy (Confidence: {1-probability:.2f})")
else:
    print("❌ Could not extract features from the audio.")