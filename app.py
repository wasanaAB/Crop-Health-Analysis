from flask import Flask, render_template, request
import numpy as np
import joblib
import tensorflow as tf

app = Flask(__name__)

# Load the trained model and scaler
model = tf.keras.models.load_model('model/crop_model.h5')
scaler = joblib.load('model/scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        ndvi = float(request.form['ndvi'])
        thermal = float(request.form['thermal'])
        elevation = float(request.form['elevation'])
        dtm = float(request.form['dtm'])

        # Prepare input for model
        input_data = np.array([[ndvi, thermal, elevation, dtm]])
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0][0]
        score_percent = round(prediction * 100, 2)

        # Interpret result
        if score_percent >= 80:
            category = "Good"
            advice = "Crop is in Good health. Maintain current practices."
        
        else:
            category = "Poor"
            advice = "Urgent intervention needed. Check for pests/disease/water stress."

        return render_template('report.html',
                               ndvi=ndvi,
                               thermal=thermal,
                               elevation=elevation,
                               dtm=dtm,
                               score=score_percent,
                               category=category,
                               advice=advice)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, port=5002)
