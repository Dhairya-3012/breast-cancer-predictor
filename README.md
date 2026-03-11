Project Title: Bio-Medical Diagnostic System using Artificial Neural Networks (ANN)


1. Project Overview
This project develops an end-to-end machine learning solution to classify biological samples as Malignant or Benign. It utilizes a real-life biological dataset, trains a deep learning model (ANN), and deploys it via a Flask web application for real-time predictions.


2. Dataset Description
Source: Breast Cancer Wisconsin (Diagnostic) Dataset.
Data Type: Tabular / Numerical (Biopsy measurements).
Features: 30 numerical features representing cell nuclei characteristics (e.g., radius, texture, perimeter, area, smoothness, and concavity).
Target: Binary Classification (0: Malignant, 1: Benign).


3. System Architecture
The system follows a classic three-tier architecture:
Data Tier: Preprocessing using StandardScaler to normalize biological variances.
Logic Tier (Model): A 3-layer Artificial Neural Network built with TensorFlow/Keras.
Presentation Tier: A Flask-based web interface for user input and result visualization.


4. Technical Implementation
A. Model Architecture (ANN)
The model is designed to capture non-linear relationships between the 30 biological markers:
Input Layer: 30 neurons (one for each biological feature).
Hidden Layer 1: 16 neurons with ReLU activation for feature extraction.
Hidden Layer 2: 8 neurons with ReLU activation for pattern refinement.
Output Layer: 1 neuron with Sigmoid activation (outputs a probability between 0 and 1).

B. Training Process
Optimizer: Adam (Adaptive Moment Estimation).
Loss Function: Binary Cross-Entropy (standard for binary classification).
Evaluation Metrics: Accuracy and F1-Score.


5. Deployment & Web App Logic
The web application allows a user to input raw biopsy data and receive an instant diagnostic result.
Backend: Flask (Python) loads the serialized model (.h5 or .keras) and the scaler (.pkl).
Preprocessing: The app ensures that the live user data is scaled exactly like the training data to maintain prediction accuracy.
Frontend: HTML5 and CSS3 provide a clean, user-friendly dashboard for medical data entry.


6. Setup and Execution Instructions
Environment Setup:
Ensure Python 3.9+ is installed. Install requirements:
pip install tensorflow flask scikit-learn pandas joblib
Training the Model:
Run python train_model.py. This generates the trained model file and the feature scaler.
Launching the Web App:
Run python app.py. Access the interface at http://127.0.0.1:5000.
Testing:
Input the 30 comma-separated values provided in the sample data to verify the "Malignant" vs "Benign" classifications.


7. Future Scope
CNN Integration: Expanding the app to accept histopathology image slides for direct image classification.

Explainable AI (XAI): Implementing LIME or SHAP to show doctors which biological feature (e.g., high cell area) most influenced the "Malignant" result.


sample data to test :

Sample 1: Likely Malignant
17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189

Sample 2: Likely Benign
13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766, 0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023, 15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259