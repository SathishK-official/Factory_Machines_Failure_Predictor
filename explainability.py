"""
Week 3: Model Explainability
Predictive Maintenance - Making the Model Interpretable
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance

print("="*70)
print("WEEK 3: MODEL EXPLAINABILITY")
print("="*70)

# ============================================================================
# LOAD MODEL AND DATA
# ============================================================================
print("\n[1/7] Loading model and data from Week 2...")

model = joblib.load('final_model.pkl')
X_test = joblib.load('X_test.pkl')
y_test = joblib.load('y_test.pkl')

feature_data = joblib.load('feature_names.pkl')
if isinstance(feature_data, dict):
    feature_names = feature_data['feature_names']
elif isinstance(feature_data, list):
    feature_names = feature_data

try:
    metadata = joblib.load('model_metadata.pkl')
    threshold = metadata['threshold']
except:
    threshold = 0.5

print(f"✓ Loaded: Model, {len(X_test)} test samples, {len(feature_names)} features")
print(f"✓ Threshold: {threshold:.3f}")

# ============================================================================
# FEATURE IMPORTANCE - MODEL BUILT-IN
# ============================================================================
print("\n[2/7] Computing feature importance (model built-in)...")

feature_importance_builtin = pd.DataFrame({
    'feature': feature_names,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Features (Model Built-in):")
print(feature_importance_builtin.head(10).to_string(index=False))

feature_importance_builtin.to_csv('feature_importance_builtin.csv', index=False)
print("✓ Saved: feature_importance_builtin.csv")

# ============================================================================
# FEATURE IMPORTANCE - PERMUTATION
# ============================================================================
print("\n[3/7] Computing permutation importance...")
print("(This measures how much prediction changes when feature is shuffled)")

# Use smaller sample for speed
sample_size = min(1000, len(X_test))
X_sample = X_test.iloc[:sample_size]
y_sample = y_test.iloc[:sample_size]

perm_importance = permutation_importance(
    model, X_sample, y_sample,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

feature_importance_perm = pd.DataFrame({
    'feature': feature_names,
    'importance': perm_importance.importances_mean,
    'std': perm_importance.importances_std
}).sort_values('importance', ascending=False)

print("\nTop 10 Features (Permutation Importance):")
print(feature_importance_perm.head(10).to_string(index=False))

feature_importance_perm.to_csv('feature_importance_permutation.csv', index=False)
print("✓ Saved: feature_importance_permutation.csv")

# ============================================================================
# LOCAL EXPLANATIONS - MANUAL COMPUTATION
# ============================================================================
print("\n[4/7] Computing local explanations...")

def compute_feature_contributions(model, X_instance, feature_names):
    """
    Compute approximate feature contributions by comparing with base prediction
    """
    # Get base prediction (with all features)
    base_pred = model.predict_proba(X_instance.reshape(1, -1))[0, 1]
    
    # Get mean values for reference
    X_mean = X_sample.mean().values
    
    # Compute contribution for each feature
    contributions = []
    for i in range(len(feature_names)):
        # Replace feature with mean
        X_modified = X_instance.copy()
        X_modified[i] = X_mean[i]
        
        # Get modified prediction
        modified_pred = model.predict_proba(X_modified.reshape(1, -1))[0, 1]
        
        # Contribution = how much prediction changes
        contribution = base_pred - modified_pred
        contributions.append(contribution)
    
    return np.array(contributions), base_pred

# Find interesting cases
y_pred_proba_sample = model.predict_proba(X_sample)[:, 1]

high_risk_idx = np.argmax(y_pred_proba_sample)
low_risk_idx = np.argmin(y_pred_proba_sample)
medium_risk_idx = np.argsort(y_pred_proba_sample)[len(y_pred_proba_sample)//2]

cases = {
    'high_risk': high_risk_idx,
    'medium_risk': medium_risk_idx,
    'low_risk': low_risk_idx
}

explanations = {}

for case_name, idx in cases.items():
    X_instance = X_sample.iloc[idx].values
    contributions, base_pred = compute_feature_contributions(model, X_instance, feature_names)
    
    explanations[case_name] = {
        'index': idx,
        'probability': y_pred_proba_sample[idx],
        'contributions': contributions,
        'feature_values': X_instance
    }
    
    print(f"\n{case_name.replace('_', ' ').title()}:")
    print(f"  Index: {idx}, Probability: {y_pred_proba_sample[idx]:.3f}")

print("\n✓ Local explanations computed")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n[5/7] Creating visualizations...")

# 1. Feature Importance Bar Plot
plt.figure(figsize=(10, 8))
top_n = min(20, len(feature_names))
plt.barh(range(top_n), feature_importance_builtin['importance'].head(top_n), color='steelblue')
plt.yticks(range(top_n), feature_importance_builtin['feature'].head(top_n))
plt.xlabel('Importance (Gain)')
plt.title('Top 20 Feature Importance (Model Built-in)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: feature_importance_bar.png")

# 2. Permutation Importance Plot
plt.figure(figsize=(10, 8))
top_features = feature_importance_perm.head(top_n)
plt.barh(range(top_n), top_features['importance'], 
         xerr=top_features['std'], color='coral')
plt.yticks(range(top_n), top_features['feature'])
plt.xlabel('Permutation Importance (Mean ± Std)')
plt.title('Top 20 Permutation Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('permutation_importance_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: permutation_importance_bar.png")

# 3. Waterfall-style plots for each case
for case_name, data in explanations.items():
    contributions_df = pd.DataFrame({
        'feature': feature_names,
        'contribution': data['contributions']
    }).sort_values('contribution', key=abs, ascending=False).head(15)
    
    plt.figure(figsize=(10, 6))
    colors = ['red' if x > 0 else 'blue' for x in contributions_df['contribution']]
    plt.barh(range(len(contributions_df)), contributions_df['contribution'], color=colors)
    plt.yticks(range(len(contributions_df)), contributions_df['feature'])
    plt.xlabel('Contribution to Failure Prediction')
    plt.title(f'Feature Contributions - {case_name.replace("_", " ").title()}\n' + 
              f'Probability: {data["probability"]:.3f}')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(f'contribution_{case_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: contribution_{case_name}.png")

# 4. Feature value distributions for top features
top_5_features = feature_importance_builtin.head(5)['feature'].tolist()

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i, feature in enumerate(top_5_features):
    feature_idx = feature_names.index(feature)
    
    # Separate by actual failure/normal
    normal_vals = X_sample[y_sample == 0].iloc[:, feature_idx]
    failure_vals = X_sample[y_sample == 1].iloc[:, feature_idx]
    
    axes[i].hist(normal_vals, bins=30, alpha=0.5, label='Normal', color='blue')
    axes[i].hist(failure_vals, bins=30, alpha=0.5, label='Failure', color='red')
    axes[i].set_xlabel('Feature Value')
    axes[i].set_ylabel('Count')
    axes[i].set_title(f'{feature}')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

axes[5].axis('off')
plt.tight_layout()
plt.savefig('top_features_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: top_features_distribution.png")

# ============================================================================
# CREATE EXPLANATION FUNCTION
# ============================================================================
print("\n[6/7] Creating explanation function...")

def explain_prediction(model, X_instance, feature_names, threshold):
    """
    Generate human-readable explanation for a single prediction.
    """
    # Convert to array
    if hasattr(X_instance, 'values'):
        X_array = X_instance.values
    else:
        X_array = np.array(X_instance)
    
    if len(X_array.shape) == 1:
        X_array = X_array.reshape(1, -1)
    
    # Get prediction
    pred_proba = model.predict_proba(X_array)[0, 1]
    pred_label = 1 if pred_proba >= threshold else 0
    
    # Get feature importance from model
    feature_importance = model.feature_importances_
    
    # Get top contributing features (based on value * importance)
    feature_scores = np.abs(X_array[0]) * feature_importance
    top_indices = np.argsort(feature_scores)[-5:][::-1]
    
    top_reasons = []
    for idx in top_indices:
        value = X_array[0][idx]
        importance = feature_importance[idx]
        direction = 'high' if value > 0 else 'low'
        
        reason = f"{feature_names[idx]}: {direction} value ({value:.2f}) " + \
                 f"with importance {importance:.3f}"
        top_reasons.append(reason)
    
    # Determine risk level
    if pred_proba >= 0.7:
        risk_level = 'HIGH'
    elif pred_proba >= 0.4:
        risk_level = 'MEDIUM'
    else:
        risk_level = 'LOW'
    
    return {
        'prediction': 'FAILURE' if pred_label == 1 else 'NORMAL',
        'probability': float(pred_proba),
        'risk_level': risk_level,
        'top_reasons': top_reasons
    }

# Test the function
test_instance = X_sample.iloc[high_risk_idx]
test_explanation = explain_prediction(model, test_instance, feature_names, threshold)

print("\nExample Explanation:")
print(f"  Prediction: {test_explanation['prediction']}")
print(f"  Probability: {test_explanation['probability']:.3f}")
print(f"  Risk Level: {test_explanation['risk_level']}")
print(f"  Top Contributing Features:")
for reason in test_explanation['top_reasons']:
    print(f"    - {reason}")

# Save function
joblib.dump(explain_prediction, 'explain_function.pkl')
print("\n✓ Saved: explain_function.pkl")

# Save a simple explainer object (just the model)
explainer_data = {
    'model': model,
    'feature_names': feature_names,
    'threshold': threshold,
    'feature_importance': feature_importance_builtin
}
joblib.dump(explainer_data, 'explainer.pkl')
print("✓ Saved: explainer.pkl")

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print("\n[7/7] Creating summary report...")

report = []
report.append("="*70)
report.append("WEEK 3: MODEL EXPLAINABILITY REPORT")
report.append("="*70)
report.append("")
report.append("MODEL INFORMATION:")
report.append(f"  Model Type: {type(model).__name__}")
report.append(f"  Features: {len(feature_names)}")
report.append(f"  Test Samples: {len(X_test)}")
report.append(f"  Decision Threshold: {threshold:.3f}")
report.append("")
report.append("TOP 10 MOST IMPORTANT FEATURES:")
for i, row in feature_importance_builtin.head(10).iterrows():
    report.append(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")
report.append("")
report.append("EXAMPLE PREDICTIONS:")
for case_name, data in explanations.items():
    report.append(f"\n{case_name.replace('_', ' ').title()}:")
    report.append(f"  Probability: {data['probability']:.3f}")
    top_contrib = pd.DataFrame({
        'feature': feature_names,
        'contribution': data['contributions']
    }).sort_values('contribution', key=abs, ascending=False).head(5)
    report.append("  Top contributing features:")
    for _, row in top_contrib.iterrows():
        direction = "increases" if row['contribution'] > 0 else "decreases"
        report.append(f"    - {row['feature']}: {direction} risk by {abs(row['contribution']):.3f}")

report_text = "\n".join(report)
with open('explainability_report.txt', 'w') as f:
    f.write(report_text)

print(report_text)
print("\n✓ Saved: explainability_report.txt")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("WEEK 3 COMPLETED SUCCESSFULLY")
print("="*70)

print("\nFiles created:")
print("  ✓ explainer.pkl - Model + metadata")
print("  ✓ explain_function.pkl - Real-time explanation function")
print("  ✓ feature_importance_builtin.csv")
print("  ✓ feature_importance_permutation.csv")
print("  ✓ feature_importance_bar.png")
print("  ✓ permutation_importance_bar.png")
print("  ✓ contribution_high_risk.png")
print("  ✓ contribution_medium_risk.png")
print("  ✓ contribution_low_risk.png")
print("  ✓ top_features_distribution.png")
print("  ✓ explainability_report.txt")

print("\nReady for Week 4!")
print("  Hand over: explainer.pkl, explain_function.pkl")
print("  Along with: final_model.pkl, model_metadata.pkl, feature_names.pkl")
print("="*70)