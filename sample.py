# ==============================================
# Parkinson's Detection from Voice Audio (Supports .wav, .mp3, .m4a)
# ==============================================
import os
import pandas as pd
import numpy as np
import parselmouth
import librosa
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from pydub import AudioSegment

# -----------------------------
# 1️⃣ Feature Extraction Function
# -----------------------------
def extract_audio_features(audio_path):
    try:
        sound = parselmouth.Sound(audio_path)

        # Pitch / f0
        try:
            pitch = sound.to_pitch()
            f0_values = pitch.selected_array['frequency']
            f0_values = f0_values[f0_values > 0]
            f0_mean = float(np.mean(f0_values)) if f0_values.size > 0 else 0.0
            f0_max = float(np.max(f0_values)) if f0_values.size > 0 else 0.0
            f0_min = float(np.min(f0_values)) if f0_values.size > 0 else 0.0
        except Exception:
            f0_mean = f0_max = f0_min = 0.0

        # Jitter, Shimmer, HNR
        jitter_local = shimmer_local = hnr = 0.0
        try:
            point_process = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 500)
            jitter_local = float(parselmouth.praat.call([sound, point_process], "Get jitter (local)", 0, 0, 75, 500, 1.3))
            shimmer_local = float(parselmouth.praat.call([sound, point_process], "Get shimmer (local)", 0, 0, 75, 500, 1.3))
            hnr = float(parselmouth.praat.call(sound, "Get harmonics-to-noise ratio", 0, 0))
        except Exception:
            pass

        # Librosa-based features
        y, sr = librosa.load(audio_path, sr=None)
        rpde = float(np.std(y) / (np.mean(np.abs(y)) + 1e-12))
        d2 = float(np.mean(np.abs(np.diff(y))))
        dfa = float(np.std(y) / (np.mean(np.abs(y)) + 1e-12))

        try:
            spread1 = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)) - 
                            np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        except Exception:
            spread1 = 0.0

        try:
            spread2 = float(np.mean(librosa.onset.onset_strength(y=y, sr=sr)))
        except Exception:
            spread2 = 0.0

        ppe = float(np.std(f0_values) / (np.mean(f0_values) + 1e-12)) if f0_values.size > 0 else 0.0

        # Return dictionary of features
        features = {
            'MDVP:Fo(Hz)': f0_mean,
            'MDVP:Fhi(Hz)': f0_max,
            'MDVP:Flo(Hz)': f0_min,
            'Jitter(%)': jitter_local * 100.0,
            'Shimmer': shimmer_local,
            'HNR': hnr,
            'RPDE': rpde,
            'D2': d2,
            'DFA': dfa,
            'spread1': spread1,
            'spread2': spread2,
            'PPE': ppe
        }
        return features
    except Exception as e:
        print("Error extracting features:", e)
        return None

# -----------------------------
# 2️⃣ Load or Train Model
# -----------------------------
dataset_path = "C:/Users/Tejas detroja/OneDrive/Desktop/minor project/voice_data/parkinsons.data"
df = pd.read_csv(dataset_path)

X = df.drop(['name', 'status'], axis=1)
y = df['status']
feature_columns = list(X.columns)

model_path = 'parkinson_voice_model.pkl'
scaler_path = 'scaler.pkl'

if os.path.exists(model_path) and os.path.exists(scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("✅ Loaded existing model and scaler.")
else:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print("✅ Model trained and saved.")

# -----------------------------
# 3️⃣ Audio Input & Conversion
# -----------------------------
audio_file = input("Enter path to audio file (.wav / .mp3 / .m4a): ")

# Convert if needed
converted_audio = None
if audio_file.lower().endswith('.m4a'):
    sound = AudioSegment.from_file(audio_file, format='m4a')
    converted_audio = "temp_audio.wav"
    sound.export(converted_audio, format='wav')
    audio_path = converted_audio
elif audio_file.lower().endswith('.mp3'):
    sound = AudioSegment.from_file(audio_file, format='mp3')
    converted_audio = "temp_audio.wav"
    sound.export(converted_audio, format='wav')
    audio_path = converted_audio
else:
    audio_path = audio_file

# -----------------------------
# 4️⃣ Prediction
# -----------------------------
features_dict = extract_audio_features(audio_path)
if features_dict is not None:
    feature_vector = [features_dict.get(col, 0.0) for col in feature_columns]
    fv = np.array(feature_vector).reshape(1, -1)
    features_scaled = scaler.transform(fv)
    prediction = model.predict(features_scaled)
    proba = model.predict_proba(features_scaled)[0]
    class_idx = list(model.classes_).index(1) if 1 in model.classes_ else 0
    confidence = proba[class_idx]

    if prediction[0] == 1:
        print(f"✅ Prediction: Parkinson's Disease (Confidence: {confidence:.2f})")
    else:
        print(f"✅ Prediction: Healthy (Confidence: {confidence:.2f})")
else:
    print("❌ Could not extract features from the audio.")

# Clean temporary file
if converted_audio and os.path.exists(converted_audio):
    os.remove(converted_audio)
