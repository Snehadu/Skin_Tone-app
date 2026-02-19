import cv2
import numpy as np
from .skin_detector import SkinDetector
import base64
from io import BytesIO
from PIL import Image

class ImageProcessor:
    def __init__(self):
        self.skin_detector = SkinDetector()
        
    def load_image(self, image_data):
        """Load image from uploaded file or base64"""
        if isinstance(image_data, str):
            # Handle base64 image
            image_data = base64.b64decode(image_data.split(',')[1])
            image = Image.open(BytesIO(image_data))
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            # Handle uploaded file
            image = cv2.imdecode(np.frombuffer(image_data.read(), np.uint8), cv2.IMREAD_COLOR)
        
        return image
    
    def detect_face(self, image):
        """Detect face in image using Haar Cascade"""
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
        
        # Return the largest face
        return max(faces, key=lambda rect: rect[2] * rect[3])
    
    def extract_face_skin(self, image, face_rect):
        """Extract skin region specifically from face area"""
        x, y, w, h = face_rect
        
        # Extract face region
        face_region = image[y:y+h, x:x+w]
        
        # Get skin region within face
        skin, mask = self.skin_detector.get_skin_region(face_region)
        
        # Remove eye and mouth regions (approximate)
        # Create a mask to exclude eyes and mouth area
        face_mask = np.ones((h, w), dtype=np.uint8) * 255
        
        # Approximate eye region (upper 40% of face, excluding center)
        eye_region_y = int(h * 0.2)
        eye_region_h = int(h * 0.2)
        face_mask[eye_region_y:eye_region_y+eye_region_h, :] = 0
        
        # Combine with skin mask
        combined_mask = cv2.bitwise_and(mask, face_mask)
        
        return skin, combined_mask
    
    def process_image_for_prediction(self, image_file):
        """Main method to process image and extract features"""
        # Load image
        image = self.load_image(image_file)
        
        # Detect face
        face_rect = self.detect_face(image)
        
        if face_rect is None:
            # If no face detected, use full image skin detection
            features = self.skin_detector.extract_skin_features(image)
        else:
            # Extract skin from face region
            skin, mask = self.extract_face_skin(image, face_rect)
            features = self.skin_detector.extract_skin_features(skin)
        
        return features
    
    def get_skin_mask_visualization(self, image_file):
        """Generate visualization of skin detection for display"""
        image = self.load_image(image_file)
        skin, mask = self.skin_detector.get_skin_region(image)
        
        # Create visualization
        # Convert mask to 3-channel for overlay
        mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_colored[mask > 0] = [0, 255, 0]  # Green overlay for skin
        
        # Blend original image with mask
        overlay = cv2.addWeighted(image, 0.7, mask_colored, 0.3, 0)
        
        # Convert back to base64 for web display
        _, buffer = cv2.imencode('.jpg', overlay)
        image_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return f"data:image/jpeg;base64,{image_base64}"