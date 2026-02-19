from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os
import sys
from utils.image_processor import ImageProcessor

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Initialize components
image_processor = ImageProcessor()

# Load the trained model and scaler
try:
    model = joblib.load('model/skin_tone_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Model not found. Please run model/train_model.py first")
    model = None
    scaler = None

# Skin tone categories
SKIN_TONES = {
    0: "Fair/Light",
    1: "Medium",
    2: "Tan/Olive",
    3: "Brown",
    4: "Dark/Deep"
}

def get_skin_tone_description(tone_class):
    """Get detailed description for each skin tone"""
    descriptions = {
        0: {
            "name": "Fair/Light",
            "description": "Light skin tone that burns easily in sun",
            "characteristics": "Pink or peach undertones, burns easily",
            "suggestions": "Use high SPF sunscreen, avoid prolonged sun exposure"
        },
        1: {
            "name": "Medium",
            "description": "Medium skin tone that tans gradually",
            "characteristics": "Golden or olive undertones, tans easily",
            "suggestions": "Good sun tolerance, still needs sun protection"
        },
        2: {
            "name": "Tan/Olive",
            "description": "Tan or olive skin tone with warm undertones",
            "characteristics": "Natural warmth, rarely burns",
            "suggestions": "Rich, warm colors complement this tone well"
        },
        3: {
            "name": "Brown",
            "description": "Brown skin tone with rich pigmentation",
            "characteristics": "Deep melanin, very sun resistant",
            "suggestions": "Vibrant colors look great, minimal sun damage risk"
        },
        4: {
            "name": "Dark/Deep",
            "description": "Deep dark skin with rich melanin",
            "characteristics": "Very sun resistant, even tone",
            "suggestions": "Bold colors pop, great for contrast"
        }
    }
    return descriptions.get(tone_class, descriptions[0])

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    if model is None or scaler is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.',
            'status': 'error'
        }), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    
    try:
        # Process image and extract features
        features = image_processor.process_image_for_prediction(file)
        
        if features is None:
            return jsonify({
                'error': 'Could not detect skin in image. Please try another photo.',
                'status': 'error'
            }), 400
        
        # Reset file pointer for visualization
        file.seek(0)
        
        # Get visualization
        visualization = image_processor.get_skin_mask_visualization(file)
        
        # Reshape features for prediction
        features = features.reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        confidence = np.max(model.predict_proba(features_scaled)) * 100
        
        # Get tone information
        tone_info = get_skin_tone_description(prediction)
        
        # Prepare response
        response = {
            'skin_tone': tone_info['name'],
            'confidence': round(confidence, 2),
            'description': tone_info['description'],
            'characteristics': tone_info['characteristics'],
            'suggestions': tone_info['suggestions'],
            'visualization': visualization,
            'status': 'success'
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'error': f'Error processing image: {str(e)}',
            'status': 'error'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

if __name__ == '__main__':
    # Train model if it doesn't exist
    if model is None:
        print("Training new model...")
        from model.train_model import SkinToneModelTrainer
        trainer = SkinToneModelTrainer()
        trainer.train_model()
        trainer.save_model('model/skin_tone_model.pkl', 'model/scaler.pkl')
        # Reload the model
        model = joblib.load('model/skin_tone_model.pkl')
        scaler = joblib.load('model/scaler.pkl')
    
    app.run(debug=True, host='0.0.0.0', port=5000)