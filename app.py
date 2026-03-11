from flask import Flask, render_template, request
import tensorflow as tf
import joblib
import numpy as np

app = Flask(__name__)

# Load the model and the scaler (created by train_model.py)
model = tf.keras.models.load_model('models/model.h5')
scaler = joblib.load('models/scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get the string from the textarea and split by comma
    raw_data = request.form['csv_data']
    features = [float(x.strip()) for x in raw_data.split(',')]
    
    final_features = scaler.transform([np.array(features)])
    prediction = model.predict(final_features)
    
    result = "Malignant" if prediction[0][0] > 0.5 else "Benign"
    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
