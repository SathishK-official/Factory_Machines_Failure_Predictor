"""
Week 2: Modeling and Imbalance Handling
Predictive Maintenance - Binary Classification
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            precision_recall_curve, auc, 
                            roc_auc_score, f1_score, make_scorer)

from imblearn.over_sampling import SMOTE

import xgboost as xgb
import lightgbm as lgb

import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("WEEK 2: MODELING & IMBALANCE HANDLING")
print("="*70)

# ============================================================================
# LOAD DATA
# ============================================================================
print("\n[1/14] Loading data...")

df = pd.read_csv('engineered_features.csv')

# Get feature names
try:
    feature_data = joblib.load('feature_names.pkl')
    if isinstance(feature_data, dict):
        feature_names = feature_data['feature_names']
    elif isinstance(feature_data, list):
        feature_names = feature_data
    else:
        raise ValueError("Unexpected format")
except:
    all_columns = df.columns.tolist()
    exclude_cols = ['failure', 'timestamp', 'machine_id']
    feature_names = [col for col in all_columns if col not in exclude_cols]
    joblib.dump({'feature_names': feature_names}, 'feature_names.pkl')

# ============================================================================
# HANDLE MISSING VALUES
# ============================================================================
print("\n[1.5/14] Checking and handling missing values...")

missing_count = df[feature_names].isnull().sum().sum()
if missing_count > 0:
    print(f"  Found {missing_count} missing values")
    print("  Filling missing values...")
    df[feature_names] = df[feature_names].fillna(method='ffill').fillna(method='bfill').fillna(0)
    remaining = df[feature_names].isnull().sum().sum()
    print(f"  ✓ Missing values handled. Remaining: {remaining}")

X = df[feature_names]
y = df['failure']

print(f"Data shape: {df.shape}")
print(f"Features: {len(feature_names)}")
print(f"Failure rate: {y.mean()*100:.2f}%")

# ============================================================================
# TRAIN-VALIDATION-TEST SPLIT
# ============================================================================
print("\n[2/14] Creating train-validation-test split...")

# Split into train (60%), validation (20%), test (20%)
train_idx = int(len(df) * 0.6)
val_idx = int(len(df) * 0.8)

X_train = X[:train_idx]
y_train = y[:train_idx]

X_val = X[train_idx:val_idx]
y_val = y[train_idx:val_idx]

X_test = X[val_idx:]
y_test = y[val_idx:]

print(f"Train: {len(X_train)} samples")
print(f"Validation: {len(X_val)} samples")
print(f"Test: {len(X_test)} samples")

joblib.dump(X_test, 'X_test.pkl')
joblib.dump(y_test, 'y_test.pkl')

# ============================================================================
# DEFINE PR-AUC FUNCTION
# ============================================================================
print("\n[3/14] Setting up PR-AUC metric...")

def calculate_pr_auc(y_true, y_pred_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    return auc(recall, precision)

# ============================================================================
# BASELINE MODEL: LOGISTIC REGRESSION
# ============================================================================
print("\n[4/14] Training Logistic Regression...")

lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42, n_jobs=-1)
lr_model.fit(X_train, y_train)
y_pred_proba_lr = lr_model.predict_proba(X_test)[:, 1]
pr_auc_lr = calculate_pr_auc(y_test, y_pred_proba_lr)

print(f"PR-AUC: {pr_auc_lr:.4f}")

# ============================================================================
# BASELINE MODEL: RANDOM FOREST
# ============================================================================
print("\n[5/14] Training Random Forest...")

rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', max_depth=10, 
                                 random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]
pr_auc_rf = calculate_pr_auc(y_test, y_pred_proba_rf)

print(f"PR-AUC: {pr_auc_rf:.4f}")

# ============================================================================
# SMOTE RESAMPLING
# ============================================================================
print("\n[6/14] Applying SMOTE...")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"Before SMOTE: Class 0={sum(y_train==0)}, Class 1={sum(y_train==1)}")
print(f"After SMOTE: Class 0={sum(y_train_smote==0)}, Class 1={sum(y_train_smote==1)}")

rf_smote = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_smote.fit(X_train_smote, y_train_smote)
y_pred_proba_smote = rf_smote.predict_proba(X_test)[:, 1]
pr_auc_smote = calculate_pr_auc(y_test, y_pred_proba_smote)

print(f"PR-AUC: {pr_auc_smote:.4f}")

# ============================================================================
# XGBOOST
# ============================================================================
print("\n[7/14] Training XGBoost...")

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)
y_pred_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
pr_auc_xgb = calculate_pr_auc(y_test, y_pred_proba_xgb)

print(f"PR-AUC: {pr_auc_xgb:.4f}")

# ============================================================================
# LIGHTGBM
# ============================================================================
print("\n[8/14] Training LightGBM...")

lgb_model = lgb.LGBMClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    class_weight='balanced',
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

lgb_model.fit(X_train, y_train)
y_pred_proba_lgb = lgb_model.predict_proba(X_test)[:, 1]
pr_auc_lgb = calculate_pr_auc(y_test, y_pred_proba_lgb)

print(f"PR-AUC: {pr_auc_lgb:.4f}")

# ============================================================================
# HYPERPARAMETER TUNING - GRID SEARCH
# ============================================================================
print("\n[9/14] Hyperparameter tuning with GridSearchCV...")
print("(Testing different parameter combinations...)")

# Define parameter grid
param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.15],
    'min_child_weight': [1, 3, 5]
}

# Use validation set for tuning
best_pr_auc = 0
best_params = None

print("Testing parameter combinations...")
count = 0
total = 3 * 3 * 3 * 3  # Total combinations

for n_est in param_grid['n_estimators']:
    for max_d in param_grid['max_depth']:
        for lr in param_grid['learning_rate']:
            for mcw in param_grid['min_child_weight']:
                count += 1
                
                model = xgb.XGBClassifier(
                    n_estimators=n_est,
                    max_depth=max_d,
                    learning_rate=lr,
                    min_child_weight=mcw,
                    scale_pos_weight=scale_pos_weight,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1
                )
                
                model.fit(X_train, y_train)
                y_val_pred = model.predict_proba(X_val)[:, 1]
                val_pr_auc = calculate_pr_auc(y_val, y_val_pred)
                
                if val_pr_auc > best_pr_auc:
                    best_pr_auc = val_pr_auc
                    best_params = {
                        'n_estimators': n_est,
                        'max_depth': max_d,
                        'learning_rate': lr,
                        'min_child_weight': mcw
                    }
                
                if count % 9 == 0:
                    print(f"  Progress: {count}/{total} combinations tested")

print(f"\nBest validation PR-AUC: {best_pr_auc:.4f}")
print(f"Best parameters: {best_params}")

# Train final model with best parameters
best_params['scale_pos_weight'] = scale_pos_weight
best_params['subsample'] = 0.8
best_params['colsample_bytree'] = 0.8
best_params['random_state'] = 42
best_params['n_jobs'] = -1

best_model = xgb.XGBClassifier(**best_params)
best_model.fit(X_train, y_train)

y_pred_proba_best = best_model.predict_proba(X_test)[:, 1]
pr_auc_best = calculate_pr_auc(y_test, y_pred_proba_best)

print(f"Test PR-AUC with tuned model: {pr_auc_best:.4f}")

# ============================================================================
# MODEL COMPARISON
# ============================================================================
print("\n[10/14] Model comparison...")

results = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'RF + SMOTE', 
              'XGBoost', 'LightGBM', 'XGBoost Tuned'],
    'PR-AUC': [pr_auc_lr, pr_auc_rf, pr_auc_smote, 
               pr_auc_xgb, pr_auc_lgb, pr_auc_best]
})

results = results.sort_values('PR-AUC', ascending=False)
print(results.to_string(index=False))
results.to_csv('model_comparison.csv', index=False)

# ============================================================================
# OPTIMAL THRESHOLD
# ============================================================================
print("\n[11/14] Finding optimal threshold...")

precision_best, recall_best, thresholds = precision_recall_curve(y_test, y_pred_proba_best)
f1_scores = 2 * (precision_best * recall_best) / (precision_best + recall_best + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

print(f"Optimal threshold: {optimal_threshold:.3f}")

y_pred_best = (y_pred_proba_best >= optimal_threshold).astype(int)

# ============================================================================
# EVALUATION
# ============================================================================
print("\n[12/14] Final evaluation...")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=['Normal', 'Failure']))

cm = confusion_matrix(y_test, y_pred_best)
print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nFinal Metrics:")
print(f"  PR-AUC: {pr_auc_best:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall: {recall:.4f}")
print(f"  F1-Score: {f1:.4f}")

# ============================================================================
# SAVE MODEL
# ============================================================================
print("\n[13/14] Saving model...")

joblib.dump(best_model, 'final_model.pkl')

metadata = {
    'threshold': optimal_threshold,
    'best_params': best_params,
    'pr_auc': pr_auc_best,
    'precision': precision,
    'recall': recall,
    'f1_score': f1
}
joblib.dump(metadata, 'model_metadata.pkl')

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n[14/14] Creating visualizations...")

# PR Curves
plt.figure(figsize=(10, 6))
precision_lr_plot, recall_lr_plot, _ = precision_recall_curve(y_test, y_pred_proba_lr)
precision_rf_plot, recall_rf_plot, _ = precision_recall_curve(y_test, y_pred_proba_rf)
precision_xgb_plot, recall_xgb_plot, _ = precision_recall_curve(y_test, y_pred_proba_xgb)
precision_best_plot, recall_best_plot, _ = precision_recall_curve(y_test, y_pred_proba_best)

plt.plot(recall_lr_plot, precision_lr_plot, label=f'LR (AUC={pr_auc_lr:.3f})', linewidth=2)
plt.plot(recall_rf_plot, precision_rf_plot, label=f'RF (AUC={pr_auc_rf:.3f})', linewidth=2)
plt.plot(recall_xgb_plot, precision_xgb_plot, label=f'XGB (AUC={pr_auc_xgb:.3f})', linewidth=2)
plt.plot(recall_best_plot, precision_best_plot, label=f'XGB Tuned (AUC={pr_auc_best:.3f})', 
         linewidth=3, linestyle='--', color='red')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curves')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pr_curves_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Normal', 'Failure'],
            yticklabels=['Normal', 'Failure'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature Importance
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 8))
top_n = min(20, len(feature_names))
plt.barh(range(top_n), feature_importance['importance'].head(top_n), color='steelblue')
plt.yticks(range(top_n), feature_importance['feature'].head(top_n))
plt.xlabel('Importance')
plt.title(f'Top {top_n} Features')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

feature_importance.to_csv('feature_importance.csv', index=False)

print("\n" + "="*70)
print("WEEK 2 COMPLETED SUCCESSFULLY")
print("="*70)
print("\nFiles created:")
print("  ✓ final_model.pkl")
print("  ✓ model_metadata.pkl")
print("  ✓ X_test.pkl, y_test.pkl")
print("  ✓ model_comparison.csv")
print("  ✓ feature_importance.csv")
print("  ✓ pr_curves_comparison.png")
print("  ✓ confusion_matrix.png")
print("  ✓ feature_importance.png")
print("="*70)