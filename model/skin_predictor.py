import cv2
import numpy as np

classes = ['Fair', 'Medium', 'Brown', 'Dark']


# 🔹 STEP 1: Detect face
def extract_face(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found or path is wrong")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # if no face detected, fallback to full image
    if len(faces) == 0:
        return img

    x, y, w, h = faces[0]
    face = img[y:y+h, x:x+w]

    return face


# 🔹 STEP 2: Extract skin color from face only
def extract_skin_color(image_path):
    face = extract_face(image_path)

    # convert to HSV
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)

    # define skin color range in HSV
    lower = np.array([0, 30, 60], dtype=np.uint8)
    upper = np.array([20, 150, 255], dtype=np.uint8)

    # mask for skin
    skin_mask = cv2.inRange(hsv, lower, upper)

    # apply mask
    skin = cv2.bitwise_and(face, face, mask=skin_mask)

    # remove black pixels
    pixels = skin.reshape(-1, 3)
    pixels = pixels[np.any(pixels != [0, 0, 0], axis=1)]

    # if no skin pixels found, fallback to face
    if len(pixels) == 0:
        pixels = face.reshape(-1, 3)

    avg_color = np.mean(pixels, axis=0)

    # convert BGR to RGB
    avg_color = avg_color[::-1]

    return avg_color



# 🔹 STEP 3: Improved classification
def classify_skin(avg_color):
    r, g, b = avg_color
    brightness = (r + g + b) / 3

    if brightness > 185:
        return 'Fair'
    elif brightness > 145:
        return 'Medium'
    elif brightness > 105:
        return 'Brown'
    else:
        return 'Dark'


# 🔹 STEP 4: Final prediction
def predict_skin_tone(image_path):
    avg = extract_skin_color(image_path)
    label = classify_skin(avg)
    return label