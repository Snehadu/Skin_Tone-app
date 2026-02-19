import numpy as np
import cv2
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import sys
sys.path.append('..')
from utils.skin_detector import SkinDetector

class SkinToneModelTrainer:
    def __init__(self):
        self.skin_detector = SkinDetector()
        self.model = None
        self.scaler = StandardScaler()
        
        # Define skin tone categories (you can adjust these)
        self.skin_tones = {
            0: "Fair/Light",
            1: "Medium",
            2: "Tan/Olive", 
            3: "Brown",
            4: "Dark/Deep"
        }
    
    def create_synthetic_dataset(self, num_samples=100):
        """Create synthetic dataset for demonstration purposes"""
        # In a real project, you would load actual images here
        # This is just for demonstration to make the project runnable
        
        X = []
        y = []
        
        for i in range(num_samples):
            # Generate synthetic features based on different skin tones
            tone_label = np.random.randint(0, 5)
            
            # RGB means (B, G, R) - different ranges for different tones
            if tone_label == 0:  # Fair
                rgb_mean = [220 + np.random.randint(-20, 20), 
                           200 + np.random.randint(-20, 20), 
                           210 + np.random.randint(-20, 20)]
            elif tone_label == 1:  # Medium
                rgb_mean = [190 + np.random.randint(-15, 15),
                           160 + np.random.randint(-15, 15),
                           170 + np.random.randint(-15, 15)]
            elif tone_label == 2:  # Tan
                rgb_mean = [160 + np.random.randint(-15, 15),
                           130 + np.random.randint(-15, 15),
                           140 + np.random.randint(-15, 15)]
            elif tone_label == 3:  # Brown
                rgb_mean = [120 + np.random.randint(-15, 15),
                           90 + np.random.randint(-15, 15),
                           100 + np.random.randint(-15, 15)]
            else:  # Dark
                rgb_mean = [70 + np.random.randint(-15, 15),
                           50 + np.random.randint(-15, 15),
                           60 + np.random.randint(-15, 15)]
            
            rgb_std = np.random.randint(5, 30, 3)
            lab_mean = np.random.randint(20, 200, 3)
            brightness = rgb_mean[0] * 0.299 + rgb_mean[1] * 0.587 + rgb_mean[2] * 0.114
            warmth = rgb_mean[2] / (rgb_mean[1] + 0.001)
            
            features = np.concatenate([rgb_mean, rgb_std, lab_mean, [brightness, warmth]])
            X.append(features)
            y.append(tone_label)
        
        return np.array(X), np.array(y)
    
    def train_model(self, X=None, y=None):
        """Train the skin tone classification model"""
        if X is None or y is None:
            # Generate synthetic data for demonstration
            print("Generating synthetic dataset...")
            X, y = self.create_synthetic_dataset(500)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest Classifier
        print("Training Random Forest model...")
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model Accuracy: {accuracy:.2f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=list(self.skin_tones.values())))
        
        return self.model, self.scaler
    
    def save_model(self, model_path='skin_tone_model.pkl', scaler_path='scaler.pkl'):
        """Save the trained model and scaler"""
        if self.model is not None:
            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)
            print(f"Model saved to {model_path}")
            print(f"Scaler saved to {scaler_path}")
        else:
            print("No model to save. Train the model first.")

if __name__ == "__main__":
    # Train and save the model
    trainer = SkinToneModelTrainer()
    trainer.train_model()
    trainer.save_model()