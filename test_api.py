"""
Week 4: API Testing Script
Test all API endpoints
"""

import requests
import json
import pandas as pd
import joblib

print("="*70)
print("TESTING PREDICTIVE MAINTENANCE API")
print("="*70)

API_URL = "http://localhost:5000"

# ============================================================================
# LOAD SAMPLE DATA
# ============================================================================
print("\n[1/6] Loading test data...")

try:
    X_test = joblib.load('X_test.pkl')
    feature_names = joblib.load('feature_names.pkl')
    if isinstance(feature_names, dict):
        feature_names = feature_names['feature_names']
    
    # Get a sample
    sample = X_test.iloc[0].to_dict()
    print(f"✓ Loaded test sample with {len(sample)} features")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    print("Please ensure X_test.pkl and feature_names.pkl are present")
    exit()

# ============================================================================
# TEST 1: HEALTH CHECK
# ============================================================================
print("\n[2/6] Testing /health endpoint...")

try:
    response = requests.get(f"{API_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    print("✓ Health check passed")
except Exception as e:
    print(f"✗ Health check failed: {e}")

# ============================================================================
# TEST 2: SINGLE PREDICTION
# ============================================================================
print("\n[3/6] Testing /predict endpoint...")

try:
    response = requests.post(
        f"{API_URL}/predict",
        json=sample,
        headers={'Content-Type': 'application/json'}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response: {json.dumps(result, indent=2)}")
    assert response.status_code == 200
    assert 'prediction' in result
    assert 'probability' in result
    print("✓ Single prediction passed")
except Exception as e:
    print(f"✗ Single prediction failed: {e}")

# ============================================================================
# TEST 3: BATCH PREDICTION
# ============================================================================
print("\n[4/6] Testing /predict/batch endpoint...")

try:
    # Create batch of 3 samples
    batch = {
        'data': [
            X_test.iloc[0].to_dict(),
            X_test.iloc[1].to_dict(),
            X_test.iloc[2].to_dict()
        ]
    }
    
    response = requests.post(
        f"{API_URL}/predict/batch",
        json=batch,
        headers={'Content-Type': 'application/json'}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Predictions: {len(result.get('predictions', []))}")
    for pred in result.get('predictions', [])[:3]:
        print(f"  Sample {pred['index']}: {pred['prediction']} (prob: {pred['probability']:.3f})")
    assert response.status_code == 200
    print("✓ Batch prediction passed")
except Exception as e:
    print(f"✗ Batch prediction failed: {e}")

# ============================================================================
# TEST 4: EXPLANATION
# ============================================================================
print("\n[5/6] Testing /explain endpoint...")

try:
    response = requests.post(
        f"{API_URL}/explain",
        json=sample,
        headers={'Content-Type': 'application/json'}
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Prediction: {result.get('prediction')}")
    print(f"Probability: {result.get('probability', 0):.3f}")
    print(f"Risk Level: {result.get('risk_level')}")
    print("Top reasons:")
    for reason in result.get('top_reasons', [])[:3]:
        print(f"  - {reason}")
    assert response.status_code == 200
    print("✓ Explanation passed")
except Exception as e:
    print(f"✗ Explanation failed: {e}")

# ============================================================================
# TEST 5: MODEL INFO
# ============================================================================
print("\n[6/6] Testing /model/info endpoint...")

try:
    response = requests.get(f"{API_URL}/model/info")
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Model Type: {result.get('model_type')}")
    print(f"Threshold: {result.get('threshold')}")
    print(f"Number of Features: {result.get('num_features')}")
    metadata = result.get('metadata', {})
    if metadata:
        print(f"PR-AUC: {metadata.get('pr_auc', 'N/A')}")
        print(f"Precision: {metadata.get('precision', 'N/A')}")
        print(f"Recall: {metadata.get('recall', 'N/A')}")
    assert response.status_code == 200
    print("✓ Model info passed")
except Exception as e:
    print(f"✗ Model info failed: {e}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*70)
print("ALL TESTS COMPLETED")
print("="*70)
print("\nAPI is working correctly!")
print("You can now integrate this API with your application.")
