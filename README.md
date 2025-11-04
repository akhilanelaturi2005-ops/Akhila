Description

This project focuses on recognizing handwritten mathematical expressions from images using deep learning.
It combines Convolutional Neural Networks (CNN) for image feature extraction and Long Short-Term Memory (LSTM) networks for sequence learning.
The goal is to automatically interpret handwritten equations and convert them into digital text format.

The model learns from a dataset containing handwritten math expressions and their corresponding answers. After training, it can predict new handwritten equations, which can be used for educational tools, automatic grading systems, and digital handwriting recognition applications.

🧠 Objectives

Develop a deep learning model capable of recognizing handwritten mathematical expressions.

Combine CNN and LSTM architectures for better accuracy in character sequence prediction.

Preprocess and normalize image data for optimal model performance.

Evaluate model performance using training and validation accuracy metrics.

⚙️ Technologies Used

Programming Language: Python 3.x

Frameworks & Libraries:

TensorFlow / Keras

NumPy & Pandas

OpenCV

Matplotlib

Pillow (PIL)

scikit-learn

Model Architecture:

Convolutional Neural Network (CNN) for image feature extraction

LSTM for sequential pattern learning

Dense layer with Softmax activation for final character prediction

🧾 Dataset

The dataset contains handwritten mathematical expressions and their answers.

Annotations are stored in an Excel file (Maths_equations_handwritten.xlsx).

Images are preprocessed (grayscale, resized to 128×128, normalized).

🧩 Model Workflow

Data Loading – Import images and expressions from Excel.

Preprocessing – Convert to grayscale, resize, normalize pixel values.

Tokenization – Convert expressions into numerical sequences.

Model Building – CNN extracts features → LSTM interprets sequences → Dense layer predicts symbols.

Training – Model trained on 80% of data, validated on 20%.

Evaluation – Accuracy and loss metrics visualized through training graphs.

📊 Results

The model shows consistent improvement in accuracy with each epoch.

Visualizations include sample images, predicted results, and training/validation accuracy curves.

🚀 How to Run

Clone the repository:

git clone https://github.com/akhilanelaturi2005-ops/Akhila.git


Install dependencies:

pip install tensorflow numpy pandas matplotlib opencv-python pillow scikit-learn


Run the main script:

python dl.lstm,cnn.py


View training progress and accuracy plots in the output window.

🧾 Future Scope

Extend model to recognize complex multi-line mathematical expressions.

Integrate symbol segmentation for better accuracy.

Deploy as a web or mobile app for real-time equation recognition.

✨ Author

Nelaturi Akhila
Integrated M.Tech (Software Engineering), VIT-AP University
📧 Email: (akhilanelaturi2005@gmail.com)
