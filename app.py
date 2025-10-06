from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the model
with open('Real_Estate_Model_Pickle', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('./index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Extract features
        size = int(data['size'])
        total_sqft = float(data['total_sqft'])
        bath = int(data['bath'])
        location = data['location']
        
        # Create feature array with all columns
        features = {
            'size': size,
            'total_sqft': total_sqft,
            'bath': bath,
            'location_Electronic City': 0,
            'location_Electronic City Phase II': 0,
            'location_Marsur': 0,
            'location_other': 0
        }
        
        # Set the appropriate location flag
        if location in features:
            features[location] = 1
        
        # Create DataFrame with correct column order
        feature_df = pd.DataFrame([features])
        
        # Make prediction
        prediction = model.predict(feature_df)[0]
        
        return jsonify({
            'success': True,
            'predicted_price': round(prediction, 2)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)