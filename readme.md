# CNN - MNIST Digit Classification

## Problem Statement
The objective of this project is to implement an image classification model using a Convolutional Neural Network (CNN) completely from scratch using NumPy and core Python only, without using deep learning frameworks such as TensorFlow, Keras, or PyTorch.

This project focuses on understanding how CNNs actually work internally by manually implementing convolution, activation, pooling, forward propagation, backward propagation, and parameter updates.

---

## Dataset Description
This project uses the MNIST Handwritten Digit Dataset from Kaggle.

- Each image is 28 × 28 grayscale.
- Each image represents a handwritten digit from 0 to 9.
- Dataset is provided in CSV format:
  - First column → Label (digit)
  - Remaining 784 columns → Pixel intensity values.

Dataset Link:  
https://www.kaggle.com/competitions/digit-recognizer/data

---

## How to Run the Project

### 1. Install Dependencies
pip install -r requirements.txt


### 2. Train the Model
python train_cnn.py


### 3. Run the Application
python -m streamlit run app.py

---

Upload a digit image to test predictions.

---

## Learning Outcome

This project demonstrates:

- How Convolutional Neural Networks work internally
- Manual implementation of forward and backward propagation
- Understanding of convolutional feature extraction
- Practical knowledge of deep learning foundations without using frameworks

