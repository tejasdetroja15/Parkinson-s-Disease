from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os
import librosa
import parselmouth
from tensorflow import keras
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ==================== Configuration ====================
UPLOAD_FOLDER = 'static/uploaded'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'm4a', 'mp3'}

# ==================== Load Models ====================
try:
    vgg_model = keras.models.load_model('models/vggforPDwave.h5')
    svm_model = joblib.load('models/svmforPDwave.pkl')
    voice_model = joblib.load('parkinson_voice_model.pkl')  # Voice model
    scaler = joblib.load('scaler.pkl')  # Voice features scaler
    print("✅ All models loaded successfully!")
except Exception as e:
    print(f"⚠️ Error loading models: {e}")

# ==================== Helper Functions ====================
def allowed_file(filename, allowed_ext):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_ext

def extract_drawing_features(img_path):
    """Extract features from spiral drawing using VGG16"""
    try:
        img = keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
        img_array = keras.preprocessing.image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        features = vgg_model.predict(img_array, verbose=0)
        return features.reshape(1, -1)
    except Exception as e:
        print(f"Error extracting drawing features: {e}")
        return None

def extract_voice_features(audio_path):
    """Extract audio features from voice recording"""
    try:
        sound = parselmouth.Sound(audio_path)
        pitch = sound.to_pitch()
        f0_values = pitch.selected_array['frequency']
        f0_values = f0_values[f0_values > 0]
        
        f0_mean = np.mean(f0_values) if len(f0_values) > 0 else 0
        f0_max = np.max(f0_values) if len(f0_values) > 0 else 0
        f0_min = np.min(f0_values) if len(f0_values) > 0 else 0

        pointProcess = parselmouth.praat.call(sound, "To PointProcess (periodic, cc)", 75, 500)
        jitter_local = parselmouth.praat.call([sound, pointProcess], "Get jitter (local)", 0, 0, 75, 500, 1.3)
        shimmer_local = parselmouth.praat.call([sound, pointProcess], "Get shimmer (local)", 0, 0, 75, 500, 1.3)
        hnr = parselmouth.praat.call(sound, "Get harmonics-to-noise ratio", 0, 0)

        y, sr = librosa.load(audio_path, sr=None)
        rpde = np.std(y) / (np.mean(np.abs(y)) + 1e-6)
        d2 = np.mean(np.abs(np.diff(y)))
        dfa = np.std(y) / (np.mean(np.abs(y)) + 1e-6)
        spread1 = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)) - np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        spread2 = np.mean(librosa.onset.onset_strength(y=y, sr=sr))
        ppe = np.std(f0_values) / (np.mean(f0_values) + 1e-6) if len(f0_values) > 0 else 0

        features = np.array([f0_mean, f0_max, f0_min, jitter_local*100, shimmer_local, hnr,
                             rpde, d2, dfa, spread1, spread2, ppe]).reshape(1, -1)
        return features
    except Exception as e:
        print(f"Error extracting voice features: {e}")
        return None

# ==================== Routes ====================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Combine drawing and voice analysis"""
    results = {
        'drawing': None,
        'voice': None,
        'combined': None,
        'error': None
    }
    
    # Process Drawing
    if 'drawing' in request.files:
        drawing_file = request.files['drawing']
        if drawing_file and allowed_file(drawing_file.filename, ALLOWED_IMAGE_EXTENSIONS):
            filename = secure_filename(drawing_file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"drawing_{filename}")
            drawing_file.save(filepath)
            
            features = extract_drawing_features(filepath)
            if features is not None:
                prediction = svm_model.predict(features)[0]
                probability = svm_model.decision_function(features)[0]
                results['drawing'] = {
                    'status': 'Parkinson Detected' if prediction == 1 else 'Healthy',
                    'confidence': float(abs(probability)),
                    'prediction': int(prediction)
                }
        else:
            results['error'] = "Invalid drawing format. Please upload PNG/JPG."
    
    # Process Voice
    if 'voice' in request.files:
        voice_file = request.files['voice']
        if voice_file and allowed_file(voice_file.filename, ALLOWED_AUDIO_EXTENSIONS):
            filename = secure_filename(voice_file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"voice_{filename}")
            voice_file.save(filepath)
            
            features = extract_voice_features(filepath)
            if features is not None:
                try:
                    features_scaled = scaler.transform(features)
                    prediction = voice_model.predict(features_scaled)[0]
                    probability = voice_model.decision_function(features_scaled)[0]
                    results['voice'] = {
                        'status': 'Parkinson Detected' if prediction == 1 else 'Healthy',
                        'confidence': float(abs(probability)),
                        'prediction': int(prediction)
                    }
                except Exception as e:
                    results['error'] = f"Voice analysis error: {str(e)}"
        else:
            results['error'] = "Invalid voice format. Please upload WAV/M4A/MP3."
    
    # Combined Analysis
    if results['drawing'] and results['voice']:
        drawing_pred = results['drawing']['prediction']
        voice_pred = results['voice']['prediction']
        drawing_conf = results['drawing']['confidence']
        voice_conf = results['voice']['confidence']
        
        # Weighted voting
        combined_score = (drawing_pred * drawing_conf + voice_pred * voice_conf) / (drawing_conf + voice_conf + 1e-6)
        combined_prediction = 1 if combined_score > 0.5 else 0
        
        results['combined'] = {
            'status': 'Parkinson Detected' if combined_prediction == 1 else 'Healthy',
            'confidence': float((drawing_conf + voice_conf) / 2),
            'consensus': 'Both tests agree' if drawing_pred == voice_pred else 'Tests have differing results'
        }
    elif results['drawing']:
        results['combined'] = results['drawing']
    elif results['voice']:
        results['combined'] = results['voice']
    
    if not results['drawing'] and not results['voice'] and not results['error']:
        results['error'] = "Please upload at least one file (drawing or voice)."
    
    return jsonify(results)

# ==================== Error Handlers ====================
@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': 'File too large. Maximum size is 50MB.'}), 413

if __name__ == '__main__':
    app.run(debug=True)