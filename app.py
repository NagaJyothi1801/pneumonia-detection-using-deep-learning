import streamlit as st
import os
import numpy as np
from keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Create uploads folder if not exists
if not os.path.exists('uploads'):
    os.makedirs('uploads')

# Load model
MODEL_PATH = r'J:\jyothi\Jyothi_Projects\pneumonia\pneumonia-detection-using-deep-learning'
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at {MODEL_PATH}")
    st.stop()

model = load_model(MODEL_PATH)
model.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

st.title('Pneumonia Detection using Deep Learning')

# Function to preprocess image
def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(150, 150), color_mode='grayscale')
    img_array = image.img_to_array(img)
    img_array = np.reshape(img_array, [-1, 150, 150, 1])

    preds = model.predict(img_array)
    class_label = int(preds[0][0] > 0.5)

    if class_label == 1:
        return "Normal"
    else:
        return "Pneumonia Detected"

# File uploader
src_file = st.file_uploader('Upload Images', type=['png','jpg','jpeg'])

if src_file is not None:
    st.image(Image.open(src_file), width=250)

    # Save uploaded file
    file_path = os.path.join('uploads', 'src.jpeg')
    with open(file_path, 'wb') as f:
        f.write(src_file.getbuffer())

    st.warning('Processing Image...')
    result = model_predict(file_path, model)
    st.success('Pneumonia Output: ' + result)
