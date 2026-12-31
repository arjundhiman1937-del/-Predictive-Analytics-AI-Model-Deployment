"""
Flask Deployment API for Trained Models
Provides REST API endpoints for model predictions.
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global model variable
loaded_model = None
model_metadata = {}


class ModelServer:
    """Flask server for serving trained models."""
    
    def __init__(self, model_path: str, host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
        self.model_path = Path(model_path)
        self.host = host
        self.port = port
        self.debug = debug
        self.app = Flask(__name__)
        CORS(self.app)
        self._setup_routes()
        
    def load_model(self) -> bool:
        """Load the trained model."""
        global loaded_model, model_metadata
        
        if not self.model_path.exists():
            logger.error(f"Model file not found: {self.model_path}")
            return False
        
        try:
            loaded_model = joblib.load(self.model_path)
            model_metadata = {
                'model_path': str(self.model_path),
                'model_type': type(loaded_model).__name__,
                'loaded_at': __import__('datetime').datetime.now().isoformat()
            }
            logger.info(f"Model loaded successfully from: {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            return False
    
    def _setup_routes(self):
        """Set up Flask routes."""
        
        @self.app.route('/')
        def index():
            """Root route - API documentation."""
            return jsonify({
                'name': 'AI Model Deployment API',
                'version': '1.0.0',
                'endpoints': {
                    '/predict': 'POST - Make predictions',
                    '/health': 'GET - Health check',
                    '/model_info': 'GET - Model information'
                }
            })
        
        @self.app.route('/health')
        def health_check():
            """Health check endpoint."""
            if loaded_model is None:
                return jsonify({
                    'status': 'error',
                    'message': 'Model not loaded'
                }), 503
            
            return jsonify({
                'status': 'healthy',
                'model_loaded': True,
                'model_type': model_metadata.get('model_type', 'unknown')
            })
        
        @self.app.route('/model_info')
        def model_info():
            """Get model information."""
            return jsonify({
                'model_path': model_metadata.get('model_path', ''),
                'model_type': model_metadata.get('model_type', 'unknown'),
                'version': model_metadata.get('version', '1.0.0')
            })
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Make predictions endpoint."""
            global loaded_model
            
            if loaded_model is None:
                return jsonify({
                    'error': 'Model not loaded'
                }), 503
            
            try:
                # Get data from request
                data = request.get_json()
                
                if data is None:
                    return jsonify({
                        'error': 'No JSON data provided'
                    }), 400
                
                # Convert to appropriate format
                if isinstance(data, dict):
                    # Single sample
                    features = np.array([list(data.values())])
                    prediction = loaded_model.predict(features)
                    prediction = prediction[0] if hasattr(prediction, '__len__') and len(prediction) == 1 else prediction
                elif isinstance(data, list):
                    # Multiple samples
                    features = np.array(data)
                    prediction = loaded_model.predict(features)
                else:
                    return jsonify({
                        'error': 'Unsupported data format'
                    }), 400
                
                # Format response
                if hasattr(loaded_model, 'predict_proba'):
                    proba = loaded_model.predict_proba(features) if 'features' not in dir() else None
                    return jsonify({
                        'prediction': prediction.tolist() if hasattr(prediction, '__len__') else prediction,
                        'probability': proba.tolist() if proba is not None else None
                    })
                else:
                    return jsonify({
                        'prediction': prediction.tolist() if hasattr(prediction, '__len__') else prediction
                    })
                    
            except Exception as e:
                logger.error(f"Prediction error: {str(e)}")
                return jsonify({
                    'error': str(e)
                }), 500
        
        @self.app.route('/batch_predict', methods=['POST'])
        def batch_predict():
            """Batch prediction endpoint."""
            global loaded_model
            
            if loaded_model is None:
                return jsonify({'error': 'Model not loaded'}), 503
            
            try:
                data = request.get_json()
                
                if data is None or 'samples' not in data:
                    return jsonify({'error': 'No samples provided'}), 400
                
                samples = np.array(data['samples'])
                predictions = loaded_model.predict(samples)
                
                return jsonify({
                    'predictions': predictions.tolist() if hasattr(predictions, '__len__') else [predictions.tolist()],
                    'count': len(predictions)
                })
                
            except Exception as e:
                logger.error(f"Batch prediction error: {str(e)}")
                return jsonify({'error': str(e)}), 500
    
    def run(self):
        """Run the Flask server."""
        logger.info(f"Starting model server on {self.host}:{self.port}")
        self.app.run(host=self.host, port=self.port, debug=self.debug)


def create_app(model_path: str, **kwargs) -> Flask:
    """Factory function to create Flask app with loaded model."""
    server = ModelServer(model_path, **kwargs)
    server.load_model()
    return server.app


if __name__ == '__main__':
    # Example usage
    import sys
    model_file = sys.argv[1] if len(sys.argv) > 1 else 'models/best_model.joblib'
    
    server = ModelServer(model_file)
    if server.load_model():
        server.run()
    else:
        print(f"Error: Could not load model from {model_file}")
        sys.exit(1)