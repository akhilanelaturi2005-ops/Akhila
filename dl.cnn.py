# --- IMPORT LIBRARIES ---
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from tensorflow.keras.preprocessing.text import Tokenizer
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
import tensorflow as tf

# --- LOAD DATA ---
annotations_path = r"C:\Users\DELL\Downloads\archive\Generated_equations_images\Maths_eqations_handwritten.xlsx"
images_path = r"C:\Users\DELL\Downloads\archive\Generated_equations_images"

annotations = pd.read_excel(annotations_path)
annotations.columns = annotations.columns.str.lower()

image_name_column = 'image_name'
expression_column = 'expression'

# Generate image filenames (1.png, 2.png, ...)
image_files = [f"{i+1}.png" for i in range(len(annotations))]

# --- PREPROCESS IMAGES ---
IMG_HEIGHT = 128
IMG_WIDTH = 128

images, labels = [], []

for i, row in annotations.iterrows():
    image_name = image_files[i]
    image_path = os.path.join(images_path, image_name)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0
    images.append(img)
    labels.append(row[expression_column])

X = np.array(images).reshape(-1, IMG_HEIGHT, IMG_WIDTH, 1)

# --- TOKENIZE LABELS ---
tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(labels)
labels_tokenized = tokenizer.texts_to_sequences(labels)

max_label_length =max(len(l) for l in labels_tokenized)
labels_tokenized = np.array([
    np.pad(l, (0, max_label_length - len(l)), constant_values=0)
    for l in labels_tokenized
])

# --- SPLIT DATA ---
X_train, X_val, y_train, y_val = train_test_split(
    X, labels_tokenized, test_size=0.2, random_state=42
)

print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)
# --- CNN MODEL ---
def cnn_model(input_shape=(128,128,1), num_classes=len(tokenizer.word_index)+1):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

cnn_model_ = cnn_model()
cnn_model_.summary()

# Train CNN
history_cnn = cnn_model_.fit(
    X_train, y_train[:,0],   # Using first character only for classification
    validation_data=(X_val, y_val[:,0]),
    epochs=10,
    batch_size=32
)

print("Final CNN Validation Accuracy:", history_cnn.history['val_accuracy'][-1])