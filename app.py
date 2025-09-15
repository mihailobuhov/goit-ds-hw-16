import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt
import pickle
import os
import gdown

# === Константы ===
VGG_MODEL_FILE_ID = "1a-NF5RgT8nppsH4UsqJgRrh86li3sYG6"
VGG_MODEL_PATH = "vgg_model.keras"

# === Назви класів ===
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# === Завантаження моделі з Google Drive (якщо не існує) ===
def download_model_if_needed(model_type):
    if model_type == "VGG16" and not os.path.exists(VGG_MODEL_PATH):
        url = f"https://drive.google.com/uc?id={VGG_MODEL_FILE_ID}"
        gdown.download(url, VGG_MODEL_PATH, quiet=False)
    return VGG_MODEL_PATH if model_type == "VGG16" else "cnn_model.keras"

# === Завантаження моделі ===
@st.cache_resource
def load_model(model_name):
    return tf.keras.models.load_model(model_name)

# === Завантаження історії тренування ===
def load_history(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)

# === Передобробка зображення ===
def preprocess_image(img, model_type):
    if model_type == 'VGG16':
        img = img.resize((32, 32))  # Ваша VGG натренирована на 32x32
        img_array = np.array(img) / 255.0  # RGB, shape (32, 32, 3)
        if img_array.ndim == 2:
            img_array = np.stack([img_array]*3, axis=-1)
    else:
        img = img.convert('L').resize((28, 28))  # Grayscale
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(28, 28, 1)
    return np.expand_dims(img_array, axis=0)

# === UI ===
st.title("🧠 Класифікація зображень з використанням нейромереж")

# Вибір моделі
model_type = st.selectbox("Оберіть модель", ["CNN", "VGG16"])

# Завантажити модель (з Google Drive при потребі)
model_file = download_model_if_needed(model_type)
history_file = "history_cnn.pkl" if model_type == "CNN" else "history_vgg.pkl"

# Завантаження моделі та історії
model = load_model(model_file)
history = load_history(history_file)

# === Вивід графіків ===
st.subheader("Графіки навчання моделі")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history['loss'], label='Train Loss')
ax[0].plot(history['val_loss'], label='Val Loss')
ax[0].set_title('Loss')
ax[0].legend()

ax[1].plot(history['accuracy'], label='Train Acc')
ax[1].plot(history['val_accuracy'], label='Val Acc')
ax[1].set_title('Accuracy')
ax[1].legend()
st.pyplot(fig)

# === Завантаження зображення ===
st.subheader("Завантажте зображення для класифікації")
uploaded_file = st.file_uploader("Виберіть зображення...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Вхідне зображення", use_column_width=True)

    img_array = preprocess_image(image, model_type)
    predictions = model.predict(img_array)[0]
    predicted_class = CLASS_NAMES[np.argmax(predictions)]

    st.subheader("Результати класифікації")
    st.write(f"**Передбачений клас:** {predicted_class}")

    # Виведення ймовірностей
    st.subheader("Ймовірності")
    st.bar_chart(predictions)