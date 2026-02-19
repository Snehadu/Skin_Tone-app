import cv2
import numpy as np

class SkinDetector:
    def __init__(self):
        # Define skin color ranges in different color spaces
        # HSV ranges for skin detection
        self.lower_hsv = np.array([0, 20, 70], dtype=np.uint8)
        self.upper_hsv = np.array([20, 255, 255], dtype=np.uint8)
        
        # YCrCb ranges for skin detection
        self.lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
        self.upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
        
    def detect_skin_hsv(self, image):
        """Detect skin using HSV color space"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
        return mask
    
    def detect_skin_ycrcb(self, image):
        """Detect skin using YCrCb color space"""
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, self.lower_ycrcb, self.upper_ycrcb)
        return mask
    
    def detect_skin_combined(self, image):
        """Combine multiple skin detection methods for better accuracy"""
        # Get masks from different color spaces
        mask_hsv = self.detect_skin_hsv(image)
        mask_ycrcb = self.detect_skin_ycrcb(image)
        
        # Combine masks (bitwise AND)
        combined_mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        return combined_mask
    
    def get_skin_region(self, image):
        """Extract skin region from image"""
        mask = self.detect_skin_combined(image)
        
        # Apply mask to get skin pixels only
        skin = cv2.bitwise_and(image, image, mask=mask)
        
        return skin, mask
    
    def extract_skin_features(self, image):
        """Extract features from skin region for classification"""
        skin, mask = self.get_skin_region(image)
        
        # Get skin pixels only
        skin_pixels = skin[mask > 0]
        
        if len(skin_pixels) == 0:
            return None
        
        # Calculate color features
        # Convert to different color spaces for feature extraction
        skin_rgb = skin_pixels.reshape(-1, 3)
        
        # Convert to LAB color space (better for color analysis)
        skin_lab = cv2.cvtColor(skin, cv2.COLOR_BGR2LAB)
        lab_pixels = skin_lab[mask > 0]
        
        # Extract features
        features = []
        
        # RGB features (mean and std)
        rgb_mean = np.mean(skin_rgb, axis=0)
        rgb_std = np.std(skin_rgb, axis=0)
        features.extend(rgb_mean)
        features.extend(rgb_std)
        
        # LAB features (mean)
        lab_mean = np.mean(lab_pixels, axis=0)
        features.extend(lab_mean)
        
        # Skin tone intensity (brightness)
        brightness = np.mean(cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY)[mask > 0])
        features.append(brightness)
        
        # Skin tone warmth (R/G ratio)
        warmth = rgb_mean[0] / (rgb_mean[1] + 0.001)  # R/G ratio
        features.append(warmth)
        
        return np.array(features)