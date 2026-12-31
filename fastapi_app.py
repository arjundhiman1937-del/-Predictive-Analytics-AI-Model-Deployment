"""
FastAPI Deployment API for Trained Models
Provides modern REST API endpoints with automatic documentation.
"""

from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Model Deployment API",
    version="1.0.0",
    description="REST API for serving trained machine learning models"
)

# Global model variable
loaded_model = None
model_metadata = {}


# Pydantic models for request/response validation
class SinglePredictionRequest(BaseModel):
    """Request model for single prediction."""
    features: Dict[str, float] = Field(
        description="Dictionary of feature names and values"
    )


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    samples: List[Dict[str, float]] = Field(
        description="List of dictionaries, each containing feature values"
    )


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    prediction: Union[float, int, List[Union[float, int]]]
    model_type: str
    timestamp: str


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    model_type: str


# Include prediction routes
@app.get("/", tags=["root"])
async def root():
    """Root endpoint - API information."""
    return {
        "message": "AI Model Deployment API",
        "version": "1.0.0",
        "documentation": "/docs",
        "endpoints": {
            "/predict": "POST - Single prediction",
            "/predict/batch": "POST - Batch prediction",
            "/health": "GET - Health check",
            "/model_info": "GET - Model information"
        }


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Health check endpoint."""
    if loaded_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_type=model_metadata.get('model_type', 'unknown')
    )


@app.get("/model_info", tags=["model"])
async def model_info():
    """Get model information."""
    return {
        "model_path": model_metadata.get('model_path', ''),
        "model_type": model_metadata.get('model_type', 'unknown'),
        "loaded_at": model_metadata.get('loaded_at', datetime.now().isoformat()),
        "version": "1.0.0"
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
async def predict(request: SinglePredictionRequest = Body(...)):
    """Make a single prediction."""
    global loaded_model
    
    if loaded_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert features to array
        features_list = list(request.features.values())
        features_array = np.array([features_list])
        
        # Make prediction
        prediction = loaded_model.predict(features_array)
        
        # Handle single vs multiple predictions
        if hasattr(prediction, '__len__') and len(prediction) == 1:
            prediction = prediction[0]
        elif not hasattr(prediction, '__len__'):
            prediction = float(prediction)
        
        # Get probability if available
        probability = None
        if hasattr(loaded_model, 'predict_proba'):
            proba = loaded_model.predict_proba(features_array)
            probability = proba[0].tolist() if len(proba[0]) > 1 else proba[0].tolist()
        
        return PredictionResponse(
            prediction=prediction,
            model_type=model_metadata.get('model_type', 'unknown'),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=PredictionResponse, tags=["prediction"])
async def batch_predict(request: BatchPredictionRequest = Body(...)):
    """Make batch predictions."""
    global loaded_model
    
    if loaded_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert samples to array
        samples = [[item for item in sample.values()] for sample in request.samples]
        features_array = np.array(samples)
        
        # Make predictions
        predictions = loaded_model.predict(features_array)
        
        # Format predictions
        if hasattr(predictions, '__len__') and len(predictions) > 1:
            predictions_list = predictions.tolist()
        else:
            predictions_list = [predictions.tolist()]
        
        return PredictionResponse(
            prediction=predictions_list,
            model_type=model_metadata.get('model_type', 'unknown'),
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Startup event to load model
@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global loaded_model, model_metadata
    
    # Try to load default model
    default_model_path = Path("models/best_model.joblib")
    
    if default_model_path.exists():
        try:
            loaded_model = joblib.load(default_model_path)
            model_metadata = {
                'model_path': str(default_model_path),
                'model_type': type(loaded_model).__name__,
                'loaded_at': datetime.now().isoformat()
            }
            logger.info(f"Model loaded successfully from: {default_model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
    else:
        logger.warning(f"No default model found at {default_model_path}")


# Run the server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)