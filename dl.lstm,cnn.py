#  Import required libraries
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

#  Set local paths to your downloaded dataset (change these to your real paths)
annotations_path = r"C:\Users\DELL\Downloads\archive\Generated_equations_images\Maths_eqations_handwritten.xlsx"
images_path = r"C:\Users\DELL\Downloads\archive\Generated_equations_images"

# Load and check annotations
annotations = pd.read_excel(annotations_path)
annotations.columns = annotations.columns.str.lower()
print("Annotations preview:\n", annotations.head())
print("Available columns:", annotations.columns)

#  Variables for column names
image_name_column = 'image_name'
expression_column = 'expression'
answer_column = 'answer'

# Generate image filenames assuming they are named as '1.png', '2.png', ...
image_files = [f"{i+1}.png" for i in range(len(annotations))]

# Display some sample images with expressions and answers
fig, axes = plt.subplots(1, 5, figsize=(20, 8))
for i in range(5):
    image_name = image_files[i]
    expression = annotations.loc[i, expression_column]
    answer = annotations.loc[i, answer_column]
    
    image_path = os.path.join(images_path, image_name)
    img = Image.open(image_path)
    
    axes[i].imshow(img, cmap='gray')
    axes[i].set_title(f"Expr: {expression}\nAns: {answer}")
    axes[i].axis('off')

plt.tight_layout()
plt.show()

#  Preprocessing images and labels
IMG_HEIGHT = 128
IMG_WIDTH = 128

images = []
labels = []

for i, row in annotations.iterrows():
    image_name = image_files[i]
    image_path = os.path.join(images_path, image_name)
    
    # Read and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Image {image_name} not found or unreadable.")
        continue
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img / 255.0  # Normalize to [0,1]
    images.append(img)
    
    # Collect label (expression)
    labels.append(row[expression_column])

#  Convert to numpy arrays
X = np.array(images).reshape(-1, IMG_HEIGHT, IMG_WIDTH, 1)

#  Tokenizing labels (character level)
tokenizer = Tokenizer(char_level=True)
tokenizer.fit_on_texts(labels)
labels_tokenized = tokenizer.texts_to_sequences(labels)

#  Padding labels to max length
max_label_length = max(len(label) for label in labels_tokenized)
labels_tokenized = np.array([
    np.pad(label, (0, max_label_length - len(label)), constant_values=0)
    for label in labels_tokenized
])

#  Split data
X_train, X_val, y_train, y_val = train_test_split(X, labels_tokenized, test_size=0.2, random_state=42)

print("Training data shape:", X_train.shape, y_train.shape)
print("Validation data shape:", X_val.shape, y_val.shape)

# Define CNN + LSTM model
def ocr_cnn_lstm_model(input_shape=(128, 128, 1), output_seq_length=max_label_length, num_classes=len(tokenizer.word_index) + 1):
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Reshape((-1, 128))(x)  # Flatten for LSTM
    x = layers.LSTM(128, return_sequences=False)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)  # Final output
    
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    return model

#  Build and show model summary
ocr_model = ocr_cnn_lstm_model()
ocr_model.summary()

#  GPU configuration (optional)
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0], [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=4096)]
        )
        logical_gpus = tf.config.experimental.list_logical_devices('GPU')
        print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
    except RuntimeError as e:
        print(e)

# Training model
history =ocr_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=32)

# OPTIONAL: Plotting training history
plt.figure(figsize=(12, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()
