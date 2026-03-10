import os
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from predict import predict_audio

app = Flask(__name__)
# Enable CORS for all routes so our React frontend can communicate with it
CORS(app)

# Create a temporary directory for uploaded files if it doesn't exist
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__name__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if the post request has the file part
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file part provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
            
        if file:
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            
            # Call our prediction pipeline
            try:
                prediction, confidence, model_name = predict_audio(filepath)
            except Exception as e:
                return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
            finally:
                # Clean up the file after prediction
                if os.path.exists(filepath):
                    try:
                        os.remove(filepath)
                    except:
                        pass
                
            return jsonify({
                "prediction": prediction,
                "confidence": confidence,
                "model": model_name
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Start the Flask app
    app.run(debug=True, port=5000)
