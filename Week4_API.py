"""
Week 4: API Deployment
Flask REST API for Predictive Maintenance
"""

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# HELPER FUNCTION FOR JSON SERIALIZATION
# ============================================================================
def convert_to_native_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_native_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native_types(item) for item in obj]
    return obj

# ============================================================================
# INITIALIZE APP
# ============================================================================
app = Flask(__name__)

print("="*70)
print("WEEK 4: PREDICTIVE MAINTENANCE API")
print("="*70)

# ============================================================================
# LOAD MODEL AND COMPONENTS
# ============================================================================
print("\nLoading model and components...")

try:
    model = joblib.load('final_model.pkl')
    print("✓ Model loaded")
except:
    print("✗ ERROR: final_model.pkl not found")
    exit()

try:
    metadata = joblib.load('model_metadata.pkl')
    threshold = float(metadata['threshold'])
    print(f"✓ Metadata loaded (threshold: {threshold:.3f})")
except:
    threshold = 0.5
    print(f"⚠ Using default threshold: {threshold}")

try:
    feature_data = joblib.load('feature_names.pkl')
    if isinstance(feature_data, dict):
        feature_names = feature_data['feature_names']
    elif isinstance(feature_data, list):
        feature_names = feature_data
    print(f"✓ Feature names loaded ({len(feature_names)} features)")
except:
    print("✗ ERROR: feature_names.pkl not found")
    exit()

try:
    explain_function = joblib.load('explain_function.pkl')
    print("✓ Explanation function loaded")
except:
    explain_function = None
    print("⚠ Explanation function not found")

try:
    explainer = joblib.load('explainer.pkl')
    print("✓ Explainer loaded")
except:
    explainer = None
    print("⚠ Explainer not found")

print("\n" + "="*70)
print("API READY!")
print("="*70)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def validate_features(data):
    """Validate that all required features are present"""
    missing = [f for f in feature_names if f not in data]
    if missing:
        return False, f"Missing features: {', '.join(missing[:5])}"
    return True, None

def make_prediction(features):
    """Make prediction and return probability"""
    try:
        # Create feature array in correct order
        X = np.array([float(features[f]) for f in feature_names]).reshape(1, -1)
        
        # Get prediction probability
        pred_proba = float(model.predict_proba(X)[0, 1])
        
        # Get prediction label
        pred_label = 1 if pred_proba >= threshold else 0
        
        return int(pred_label), pred_proba
    except Exception as e:
        raise Exception(f"Prediction error: {str(e)}")

def get_explanation(features):
    """Get explanation for prediction"""
    if explain_function is None:
        return None
    
    try:
        X = np.array([float(features[f]) for f in feature_names])
        explanation = explain_function(model, X, feature_names, threshold)
        # Convert numpy types
        explanation = convert_to_native_types(explanation)
        return explanation
    except Exception as e:
        print(f"Explanation error: {e}")
        return None

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def home():
    """API home page"""
    return jsonify({
        'message': 'Predictive Maintenance API',
        'version': '1.0',
        'endpoints': {
            '/health': 'GET - Check API health',
            '/predict': 'POST - Make failure prediction',
            '/predict/batch': 'POST - Batch predictions',
            '/explain': 'POST - Get prediction explanation',
            '/model/info': 'GET - Get model information'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'threshold': float(threshold),
        'features': len(feature_names)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Single prediction endpoint
    
    Expected JSON format:
    {
        "feature_name_1": value1,
        "feature_name_2": value2,
        ...
    }
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate features
        valid, error = validate_features(data)
        if not valid:
            return jsonify({'error': error}), 400
        
        # Make prediction
        pred_label, pred_proba = make_prediction(data)
        
        # Determine risk level
        if pred_proba >= 0.7:
            risk_level = 'HIGH'
        elif pred_proba >= 0.4:
            risk_level = 'MEDIUM'
        else:
            risk_level = 'LOW'
        
        # Build response
        response = {
            'prediction': 'FAILURE' if pred_label == 1 else 'NORMAL',
            'probability': float(pred_proba),
            'risk_level': risk_level,
            'threshold': float(threshold),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction endpoint
    
    Expected JSON format:
    {
        "data": [
            {"feature1": val1, "feature2": val2, ...},
            {"feature1": val1, "feature2": val2, ...}
        ]
    }
    """
    try:
        # Get JSON data
        request_data = request.get_json()
        
        if not request_data or 'data' not in request_data:
            return jsonify({'error': 'No data provided'}), 400
        
        data_list = request_data['data']
        
        if not isinstance(data_list, list):
            return jsonify({'error': 'Data must be a list'}), 400
        
        # Process each record
        results = []
        for i, data in enumerate(data_list):
            # Validate features
            valid, error = validate_features(data)
            if not valid:
                results.append({
                    'index': i,
                    'error': error
                })
                continue
            
            # Make prediction
            pred_label, pred_proba = make_prediction(data)
            
            # Determine risk level
            if pred_proba >= 0.7:
                risk_level = 'HIGH'
            elif pred_proba >= 0.4:
                risk_level = 'MEDIUM'
            else:
                risk_level = 'LOW'
            
            results.append({
                'index': i,
                'prediction': 'FAILURE' if pred_label == 1 else 'NORMAL',
                'probability': float(pred_proba),
                'risk_level': risk_level
            })
        
        return jsonify({
            'predictions': results,
            'total': len(results),
            'timestamp': pd.Timestamp.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/explain', methods=['POST'])
def explain():
    """
    Get explanation for prediction
    
    Expected JSON format:
    {
        "feature_name_1": value1,
        "feature_name_2": value2,
        ...
    }
    """
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate features
        valid, error = validate_features(data)
        if not valid:
            return jsonify({'error': error}), 400
        
        # Make prediction
        pred_label, pred_proba = make_prediction(data)
        
        # Get explanation
        explanation = get_explanation(data)
        
        if explanation is None:
            # Provide basic explanation without explainer
            explanation = {
                'prediction': 'FAILURE' if pred_label == 1 else 'NORMAL',
                'probability': float(pred_proba),
                'risk_level': 'HIGH' if pred_proba >= 0.7 else 'MEDIUM' if pred_proba >= 0.4 else 'LOW',
                'message': 'Detailed explanation not available'
            }
        
        # Add timestamp
        explanation['timestamp'] = pd.Timestamp.now().isoformat()
        
        return jsonify(explanation)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        info = {
            'model_type': type(model).__name__,
            'threshold': float(threshold),
            'num_features': len(feature_names),
            'features': feature_names
        }
        
        # Add metadata if available
        if metadata:
            info['metadata'] = {
                'pr_auc': float(metadata.get('pr_auc', 0)) if metadata.get('pr_auc') else None,
                'precision': float(metadata.get('precision', 0)) if metadata.get('precision') else None,
                'recall': float(metadata.get('recall', 0)) if metadata.get('recall') else None,
                'f1_score': float(metadata.get('f1_score', 0)) if metadata.get('f1_score') else None
            }
        
        return jsonify(info)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == '__main__':
    print("\nStarting API server...")
    print("Access API at: http://localhost:5000")
    print("\nAvailable endpoints:")
    print("  GET  /              - API home")
    print("  GET  /health        - Health check")
    print("  POST /predict       - Single prediction")
    print("  POST /predict/batch - Batch predictions")
    print("  POST /explain       - Get explanation")
    print("  GET  /model/info    - Model information")
    print("\nPress Ctrl+C to stop")
    print("="*70)
    
    app.run(host='0.0.0.0', port=5000, debug=False)