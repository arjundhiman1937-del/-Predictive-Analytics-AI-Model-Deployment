"""
Interactive Dashboards for Prediction Analysis
Using Plotly Dash for interactive visualization.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
from pathlib import Path
import json
from typing import Dict, Any, Optional, List


class PredictionDashboard:
    """Interactive dashboard for prediction analysis."""
    
    def __init__(self, data_path: Optional[str] = None, model_path: Optional[str] = None):
        self.data_path = data_path
        self.model_path = model_path
        self.app = None
        self.df = None
        self.model = None
        
    def load_data(self, filename: str = "processed_data.csv") -> None:
        """Load data for dashboard."""
        data_file = Path(self.data_path) / filename if self.data_path else Path(filename)
        
        if data_file.exists():
            self.df = pd.read_csv(data_file)
            print(f"Loaded data: {self.df.shape}")
        else:
            print(f"Data file not found: {data_file}")
            self._create_sample_data()
    
    def _create_sample_data(self, n_samples: int = 100) -> None:
        """Create sample data for demonstration."""
        np.random.seed(42)
        n_features = 5
        
        self.df = pd.DataFrame({
            'feature_1': np.random.randn(n_samples),
            'feature_2': np.random.randn(n_samples),
            'feature_3': np.random.randn(n_samples),
            'feature_4': np.random.randn(n_samples),
            'feature_5': np.random.randn(n_samples),
            'target': np.random.randint(0, 2, n_samples),
            'id': range(n_samples)
        })
        
        print(f"Created sample data: {self.df.shape}")
    
    def load_model(self, model_filename: str = "best_model.joblib") -> None:
        """Load trained model."""
        if self.data_path:
            model_file = Path(self.data_path) / "models" / model_filename
        else:
            model_file = Path(model_filename)
        
        if model_file.exists():
            import joblib
            self.model = joblib.load(model_file)
            print(f"Loaded model: {model_file}")
        else:
            print(f"Model file not found: {model_file}")
            self.model = None
    
    def create_layout(self) -> html.Div:
        """Create the dashboard layout."""
        return html.Div([
            # Header
            html.Header([
                html.H1("📊 Predictive Analytics Dashboard", 
                       className="display-4"),
                html.P("Interactive analysis of ML model predictions", 
                       className="lead")
            ], className="py-4 bg-primary text-white"),
            
            # Main content
            html.Main([
                # Sidebar
                html.Div([
                    html.H4("Analysis Options", className="mb-3"),
                    
                    # Dataset selector
                    html.Div([
                        html.Label("Select Dataset:"),
                        dcc.Dropdown(
                            id='dataset-dropdown',
                            options=[
                                {'label': 'Sample Data', 'value': 'sample'},
                            ],
                            value='sample',
                            className="mb-3"
                        ),
                        
                        # Model selector
                        html.Div([
                            html.Label("Select Model:"),
                            dcc.Dropdown(
                                id='model-dropdown',
                                options=[
                                    {'label': 'Loaded Model', 'value': 'loaded'},
                                ],
                                value='loaded',
                                className="mb-3"
                            ),
                        ]),
                        
                        # Metric selector
                        html.Div([
                            html.Label("Select Metric:"),
                            dcc.Dropdown(
                                id='metric-dropdown',
                                options=[
                                    {'label': 'Accuracy', 'value': 'accuracy'},
                                    {'label': 'Loss', 'value': 'loss'},
                                ],
                                value='accuracy',
                                className="mb-3"
                            ),
                        ]),
                    ], style={'padding': '20px', 'background': '#f8f9fa', 'height': 'auto'}),
                    
                    # Info box
                    html.Div(id='info-box', style={'padding': '10px', 'background': '#e9ecef', 'marginTop': '20px'}),
                    
                ], className="sidebar col-md-3", style={'height': '100vh', 'overflowY': 'auto'}),
                
                # Main content area
                html.Div([
                    # Overview cards
                    html.Div([
                        html.Div([
                            html.Div(id='card-accuracy', className="card stat-card"),
                            html.Div(id='card-loss', className="card stat-card"),
                            html.Div(id='card-r2', className="card stat-card"),
                        ], className="row mb-4"),
                        
                        # Charts area
                        html.Div([
                            html.Div([
                                dcc.Graph(id='actual-vs-predicted-chart'),
                            ], className="col-md-6"),
                            
                            html.Div([
                                dcc.Graph(id='residuals-chart'),
                            ], className="col-md-6"),
                        ], className="row"),
                        
                        # Prediction input section
                        html.Div([
                            html.H5("Make a Prediction", className="mb-3"),
                            
                            html.Div([
                                html.Div([
                                    html.Label("Feature 1"),
                                    dcc.Input(id='pred-feature1', type='number', value=0.0),
                                ], className="mb-2"),
                                html.Div([
                                    html.Label("Feature 2"),
                                    dcc.Input(id='pred-feature2', type='number', value=0.0),
                                ], className="mb-2"),
                                html.Div([
                                    html.Label("Feature 3"),
                                    dcc.Input(id='pred-feature3', type='number', value=0.0),
                                ], className="mb-2"),
                            ], className="row"),
                            
                            html.Button('Predict', id='predict-button', n_clicks=0, 
                                       className="btn btn-primary w-100 mt-3"),
                            
                            html.Div(id='prediction-result', className="mt-3"),
                        ]),
                    ], className="main-content col-md-9", style={'padding': '20px'}),
                    
                ], className="row"),
            ], className="container-fluid"),
            
            # Footer
            html.Footer([
                html.P("Predictive Analytics & AI Model Deployment Project", 
                      className="text-center text-muted small"),
            ], className="py-4 bg-light"),
        ])
    
    def register_callbacks(self) -> None:
        """Register dashboard callbacks."""
        
        @callback(
            Output('prediction-result', 'children'),
            Input('predict-button', 'n_clicks'),
            Input('pred-feature1', 'value'),
            Input('pred-feature2', 'value'),
            Input('pred-feature3', 'value'),
            prevent_initial_call=True
        )
        def update_prediction(n_clicks, f1, f2, f3):
            """Update prediction result."""
            if self.model is None:
                return html.Div([
                    html.P("No model loaded", className="text-danger"),
                ])
            
            try:
                # Make prediction
                features = np.array([[f1, f2, f3]])
                prediction = self.model.predict(features)
                
                # Format result
                if isinstance(prediction, np.ndarray) and len(prediction) == 1:
                    prediction = prediction[0]
                
                # Determine if classification or regression
                if self.model and hasattr(self.model, 'classes_'):
                    # Classification
                    classes = self.model.classes_.tolist()
                    result_html = html.Div([
                        html.H5("Prediction Result:"),
                        html.P(f"Predicted class: {prediction} (Class: {classes[int(prediction)] if int(prediction) < len(classes) else 'N/A'})"),
                        html.P("Confidence: High" if prediction > 0.5 else "Confidence: Low"),
                    ])
                else:
                    # Regression
                    result_html = html.Div([
                        html.H5("Prediction Result:"),
                        html.P(f"Predicted value: {prediction:.4f}"),
                    ])
                
                return result_html
                
            except Exception as e:
                return html.Div([
                    html.P(f"Error: {str(e)}", className="text-danger"),
                ])
        
        @callback(
            Output('info-box', 'children'),
            Input('dataset-dropdown', 'value'),
            Input('model-dropdown', 'value')
        )
        def update_info(dataset_val, model_val):
            """Update info box."""
            info_parts = []
            
            if dataset_val:
                info_parts.append(f"✓ Dataset loaded: {dataset_val}")
            
            if model_val and self.model:
                model_type = type(self.model).__name__
                info_parts.append(f"✓ Model loaded: {model_type}")
            
            return html.Ul([html.Li(text) for text in info_parts])
    
    def run(self, host: str = '0.0.0.0', port: int = 8050, debug: bool = True) -> None:
        """Run the dashboard."""
        if self.app is None:
            self.app = Dash(
                __name__,
                external_stylesheets=[dbc.themes.BOOTSTRAP],
                title="Predictive Analytics Dashboard"
            )
            
            self.app.layout = self.create_layout()
            self.register_callbacks()
        
        print(f"Starting dashboard at http://{host}:{port}")
        self.app.run_server(host=host, port=port, debug=debug)


# Quick start function
def quick_dashboard(data_path: Optional[str] = None, 
                    model_path: Optional[str] = None,
                    host: str = '0.0.0.0', 
                    port: int = 8050) -> None:
    """Quick start for the dashboard."""
    dashboard = PredictionDashboard(data_path, model_path)
    dashboard.load_data()
    dashboard.load_model()
    dashboard.run(host=host, port=port)