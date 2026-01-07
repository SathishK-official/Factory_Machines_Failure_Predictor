"""
Example Client: How to Use the Predictive Maintenance API
"""

import requests
import json
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
API_URL = "http://localhost:5000"

# ============================================================================
# EXAMPLE 1: SINGLE PREDICTION
# ============================================================================
print("="*70)
print("EXAMPLE 1: Single Prediction")
print("="*70)

# Sample sensor data (replace with your actual sensor readings)
sensor_data = {
    'vibration_mean_1h': 25.5,
    'vibration_mean_6h': 24.8,
    'vibration_mean_12h': 25.2,
    'temperature_mean_1h': 65.2,
    'temperature_mean_6h': 64.5,
    'temperature_mean_12h': 65.0,
    'pressure_mean_1h': 100.5,
    'pressure_mean_6h': 100.2,
    'pressure_mean_12h': 100.3,
    # ... (include all 54 features)
}

# Make prediction
response = requests.post(
    f"{API_URL}/predict",
    json=sensor_data,
    headers={'Content-Type': 'application/json'}
)

if response.status_code == 200:
    result = response.json()
    print(f"\nPrediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.1%}")
    print(f"Risk Level: {result['risk_level']}")
    
    if result['prediction'] == 'FAILURE':
        print("\n⚠️ WARNING: Machine failure predicted!")
        print("Action: Schedule maintenance immediately")
    else:
        print("\n✓ Machine operating normally")
else:
    print(f"Error: {response.status_code}")

# ============================================================================
# EXAMPLE 2: GET EXPLANATION
# ============================================================================
print("\n" + "="*70)
print("EXAMPLE 2: Get Explanation")
print("="*70)

response = requests.post(
    f"{API_URL}/explain",
    json=sensor_data,
    headers={'Content-Type': 'application/json'}
)

if response.status_code == 200:
    result = response.json()
    print(f"\nPrediction: {result['prediction']}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"\nTop Contributing Factors:")
    for i, reason in enumerate(result['top_reasons'], 1):
        print(f"  {i}. {reason}")
else:
    print(f"Error: {response.status_code}")

# ============================================================================
# EXAMPLE 3: BATCH PREDICTIONS (MULTIPLE MACHINES)
# ============================================================================
print("\n" + "="*70)
print("EXAMPLE 3: Batch Predictions")
print("="*70)

# Sample data for 3 machines
machines_data = {
    'data': [
        sensor_data,  # Machine 1
        sensor_data,  # Machine 2
        sensor_data,  # Machine 3
    ]
}

response = requests.post(
    f"{API_URL}/predict/batch",
    json=machines_data,
    headers={'Content-Type': 'application/json'}
)

if response.status_code == 200:
    result = response.json()
    print(f"\nProcessed {result['total']} machines:")
    
    failures = 0
    for pred in result['predictions']:
        status = "⚠️ FAILURE" if pred['prediction'] == 'FAILURE' else "✓ NORMAL"
        print(f"  Machine {pred['index']}: {status} (prob: {pred['probability']:.1%})")
        if pred['prediction'] == 'FAILURE':
            failures += 1
    
    print(f"\nSummary: {failures} machines need attention")
else:
    print(f"Error: {response.status_code}")

# ============================================================================
# EXAMPLE 4: REAL-TIME MONITORING LOOP
# ============================================================================
print("\n" + "="*70)
print("EXAMPLE 4: Real-Time Monitoring")
print("="*70)

import time

print("\nMonitoring machine (Ctrl+C to stop)...")

try:
    for i in range(5):  # Monitor 5 times
        # In real scenario, get fresh sensor data here
        response = requests.post(
            f"{API_URL}/predict",
            json=sensor_data,
            headers={'Content-Type': 'application/json'}
        )
        
        if response.status_code == 200:
            result = response.json()
            timestamp = pd.Timestamp.now().strftime("%H:%M:%S")
            status = "⚠️ ALERT" if result['prediction'] == 'FAILURE' else "✓ OK"
            print(f"[{timestamp}] {status} - Probability: {result['probability']:.1%}")
        
        time.sleep(2)  # Check every 2 seconds
        
except KeyboardInterrupt:
    print("\nMonitoring stopped")

# ============================================================================
# EXAMPLE 5: ALERT SYSTEM
# ============================================================================
print("\n" + "="*70)
print("EXAMPLE 5: Alert System")
print("="*70)

def check_and_alert(sensor_data, alert_threshold=0.7):
    """
    Check sensor data and send alert if failure probability is high
    """
    response = requests.post(
        f"{API_URL}/predict",
        json=sensor_data,
        headers={'Content-Type': 'application/json'}
    )
    
    if response.status_code == 200:
        result = response.json()
        
        if result['probability'] >= alert_threshold:
            # Send alert (email, SMS, notification, etc.)
            print(f"\n🚨 HIGH RISK ALERT!")
            print(f"   Failure Probability: {result['probability']:.1%}")
            print(f"   Risk Level: {result['risk_level']}")
            print(f"   Action Required: Immediate maintenance")
            
            # Get explanation
            explain_response = requests.post(
                f"{API_URL}/explain",
                json=sensor_data,
                headers={'Content-Type': 'application/json'}
            )
            
            if explain_response.status_code == 200:
                explanation = explain_response.json()
                print(f"\n   Root Causes:")
                for reason in explanation['top_reasons'][:3]:
                    print(f"     - {reason}")
            
            return True
        else:
            print(f"✓ Machine status normal (risk: {result['probability']:.1%})")
            return False
    else:
        print(f"Error checking machine status")
        return False

# Test alert system
check_and_alert(sensor_data)

print("\n" + "="*70)
print("EXAMPLES COMPLETED")
print("="*70)
print("\nIntegrate these patterns into your application!")
