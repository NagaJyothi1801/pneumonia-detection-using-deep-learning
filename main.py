from keras.models import load_model
import cv2
import numpy as np
import os

# Load model
MODEL_PATH = 'J:/jyothi/Jyothi_Projects/pneumonia/model.h5'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model = load_model(MODEL_PATH)
model.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

# Function to preprocess and predict
def predict_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (150, 150))
    img = np.reshape(img, [-1, 150, 150, 1])  # Shape: (1, 150, 150, 1)
    
    prediction = model.predict(img)
    class_label = int(prediction[0][0] > 0.5)  # 0 or 1
    return class_label

# Predict images
print(predict_image('mad_p5.jpeg'))
print(predict_image('mad_normal2.jpeg'))