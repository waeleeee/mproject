"""
Phase 2: Supervised Learning - Classification and Regression
This script builds multiple classification and regression models,
performs hyperparameter tuning, and compares performance metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, r2_score, mean_absolute_error
)
from sklearn.model_selection import GridSearchCV, cross_val_score
import shap
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("PHASE 2: SUPERVISED LEARNING - CLASSIFICATION AND REGRESSION")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n1. LOADING DATA")
print("-" * 80)

X_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_train.csv')
X_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_val.csv')
X_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_test.csv')

y_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_train.csv')['Categorie'].values
y_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_val.csv')['Categorie'].values
y_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_test.csv')['Categorie'].values

print(f"Training set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")
print(f"Test set: {X_test.shape}")

# ============================================================================
# 2. CLASSIFICATION MODELS
# ============================================================================

print("\n2. CLASSIFICATION MODELS")
print("-" * 80)

# Define classifiers
classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

# Train and evaluate classifiers
classification_results = {}

for name, clf in classifiers.items():
    print(f"\nTraining {name}...")
    
    # Train
    clf.fit(X_train, y_train)
    
    # Predictions
    y_pred_train = clf.predict(X_train)
    y_pred_val = clf.predict(X_val)
    y_pred_test = clf.predict(X_test)
    
    # Metrics
    train_acc = accuracy_score(y_train, y_pred_train)
    val_acc = accuracy_score(y_val, y_pred_val)
    test_acc = accuracy_score(y_test, y_pred_test)
    
    precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
    
    classification_results[name] = {
        'model': clf,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'y_pred_test': y_pred_test,
        'confusion_matrix': confusion_matrix(y_test, y_pred_test)
    }
    
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Val Accuracy: {val_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

# ============================================================================
# 3. HYPERPARAMETER TUNING
# ============================================================================

print("\n3. HYPERPARAMETER TUNING (GridSearchCV)")
print("-" * 80)

# Tune Random Forest
print("\nTuning Random Forest...")
rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    rf_params,
    cv=3,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)
rf_grid.fit(X_train, y_train)

print(f"Best Random Forest params: {rf_grid.best_params_}")
print(f"Best CV score: {rf_grid.best_score_:.4f}")

# Evaluate best model
best_rf = rf_grid.best_estimator_
y_pred_rf = best_rf.predict(X_test)
rf_test_acc = accuracy_score(y_test, y_pred_rf)
print(f"Test Accuracy: {rf_test_acc:.4f}")

# Update results with tuned model
classification_results['Random Forest (Tuned)'] = {
    'model': best_rf,
    'train_acc': accuracy_score(y_train, best_rf.predict(X_train)),
    'val_acc': accuracy_score(y_val, best_rf.predict(X_val)),
    'test_acc': rf_test_acc,
    'precision': precision_score(y_test, y_pred_rf, average='weighted', zero_division=0),
    'recall': recall_score(y_test, y_pred_rf, average='weighted', zero_division=0),
    'f1': f1_score(y_test, y_pred_rf, average='weighted', zero_division=0),
    'y_pred_test': y_pred_rf,
    'confusion_matrix': confusion_matrix(y_test, y_pred_rf)
}

# ============================================================================
# 4. FEATURE IMPORTANCE (SHAP VALUES)
# ============================================================================

print("\n4. FEATURE IMPORTANCE ANALYSIS (SHAP)")
print("-" * 80)

print("\nCalculating SHAP values for Random Forest (Tuned)...")
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test.iloc[:100])  # Use subset for speed

# Plot feature importance
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X_test.iloc[:100], plot_type="bar", show=False)
plt.title('SHAP Feature Importance - Classification', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/06_shap_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_shap_feature_importance.png")
plt.close()

# ============================================================================
# 5. CONFUSION MATRICES
# ============================================================================

print("\n5. CONFUSION MATRICES")
print("-" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Confusion Matrices - Classification Models', fontsize=16, fontweight='bold')

model_names = list(classification_results.keys())[:4]
for idx, name in enumerate(model_names):
    ax = axes[idx // 2, idx % 2]
    cm = classification_results[name]['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(f'{name} (Acc: {classification_results[name]["test_acc"]:.3f})')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/07_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 07_confusion_matrices.png")
plt.close()

# ============================================================================
# 6. CLASSIFICATION REPORT
# ============================================================================

print("\n6. CLASSIFICATION REPORT (Best Model)")
print("-" * 80)

best_model = best_rf
y_pred_best = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, zero_division=0))

# ============================================================================
# 7. REGRESSION MODELS (Price Estimation)
# ============================================================================

print("\n7. REGRESSION MODELS (Price Estimation)")
print("-" * 80)

# Load original data to get Prix_Revente
df_processed = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/dataset_processed.csv')

# Get target variable for regression (Prix_Revente - already standardized)
y_train_reg = df_processed.iloc[X_train.index]['Prix_Revente'].values
y_val_reg = df_processed.iloc[X_val.index]['Prix_Revente'].values
y_test_reg = df_processed.iloc[X_test.index]['Prix_Revente'].values

# Define regressors
regressors = {
    'Ridge': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

regression_results = {}

for name, reg in regressors.items():
    print(f"\nTraining {name}...")
    
    # Train
    reg.fit(X_train, y_train_reg)
    
    # Predictions
    y_pred_train_reg = reg.predict(X_train)
    y_pred_val_reg = reg.predict(X_val)
    y_pred_test_reg = reg.predict(X_test)
    
    # Metrics
    train_r2 = r2_score(y_train_reg, y_pred_train_reg)
    val_r2 = r2_score(y_val_reg, y_pred_val_reg)
    test_r2 = r2_score(y_test_reg, y_pred_test_reg)
    
    test_mae = mean_absolute_error(y_test_reg, y_pred_test_reg)
    test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_test_reg))
    
    regression_results[name] = {
        'model': reg,
        'train_r2': train_r2,
        'val_r2': val_r2,
        'test_r2': test_r2,
        'mae': test_mae,
        'rmse': test_rmse,
        'y_pred_test': y_pred_test_reg
    }
    
    print(f"  Train R²: {train_r2:.4f}")
    print(f"  Val R²: {val_r2:.4f}")
    print(f"  Test R²: {test_r2:.4f}")
    print(f"  MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f}")

# ============================================================================
# 8. REGRESSION VISUALIZATION
# ============================================================================

print("\n8. REGRESSION VISUALIZATION")
print("-" * 80)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Regression Models - Actual vs Predicted Price', fontsize=14, fontweight='bold')

for idx, (name, results) in enumerate(regression_results.items()):
    ax = axes[idx]
    y_pred = results['y_pred_test']
    
    ax.scatter(y_test_reg, y_pred, alpha=0.5, s=20)
    ax.plot([y_test_reg.min(), y_test_reg.max()], 
            [y_test_reg.min(), y_test_reg.max()], 
            'r--', lw=2)
    
    ax.set_xlabel('Actual Price')
    ax.set_ylabel('Predicted Price')
    ax.set_title(f'{name} (R²: {results["test_r2"]:.3f})')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/08_regression_predictions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 08_regression_predictions.png")
plt.close()

# ============================================================================
# 9. MODEL COMPARISON SUMMARY
# ============================================================================

print("\n9. MODEL COMPARISON SUMMARY")
print("-" * 80)

# Classification comparison
clf_comparison = pd.DataFrame({
    'Model': list(classification_results.keys()),
    'Train Acc': [classification_results[m]['train_acc'] for m in classification_results.keys()],
    'Val Acc': [classification_results[m]['val_acc'] for m in classification_results.keys()],
    'Test Acc': [classification_results[m]['test_acc'] for m in classification_results.keys()],
    'Precision': [classification_results[m]['precision'] for m in classification_results.keys()],
    'Recall': [classification_results[m]['recall'] for m in classification_results.keys()],
    'F1-Score': [classification_results[m]['f1'] for m in classification_results.keys()]
})

print("\nCLASSIFICATION MODELS COMPARISON:")
print(clf_comparison.to_string(index=False))

# Regression comparison
reg_comparison = pd.DataFrame({
    'Model': list(regression_results.keys()),
    'Train R²': [regression_results[m]['train_r2'] for m in regression_results.keys()],
    'Val R²': [regression_results[m]['val_r2'] for m in regression_results.keys()],
    'Test R²': [regression_results[m]['test_r2'] for m in regression_results.keys()],
    'MAE': [regression_results[m]['mae'] for m in regression_results.keys()],
    'RMSE': [regression_results[m]['rmse'] for m in regression_results.keys()]
})

print("\nREGRESSION MODELS COMPARISON:")
print(reg_comparison.to_string(index=False))

# ============================================================================
# 10. SAVE MODELS
# ============================================================================

print("\n10. SAVING MODELS")
print("-" * 80)

# Save best classification model
with open('/home/ubuntu/eco-smart-classifier/models/best_classifier.pkl', 'wb') as f:
    pickle.dump(best_rf, f)
print("✓ Saved: best_classifier.pkl")

# Save best regression model
best_regressor = regression_results['Gradient Boosting']['model']
with open('/home/ubuntu/eco-smart-classifier/models/best_regressor.pkl', 'wb') as f:
    pickle.dump(best_regressor, f)
print("✓ Saved: best_regressor.pkl")

# Save results
with open('/home/ubuntu/eco-smart-classifier/models/classification_results.pkl', 'wb') as f:
    pickle.dump(classification_results, f)
with open('/home/ubuntu/eco-smart-classifier/models/regression_results.pkl', 'wb') as f:
    pickle.dump(regression_results, f)

# Save comparison tables
clf_comparison.to_csv('/home/ubuntu/eco-smart-classifier/data/classification_comparison.csv', index=False)
reg_comparison.to_csv('/home/ubuntu/eco-smart-classifier/data/regression_comparison.csv', index=False)

print("\n" + "=" * 80)
print("PHASE 2 COMPLETE: Supervised learning models trained and evaluated!")
print("=" * 80)
print("\nBest Classification Model: Random Forest (Tuned)")
print(f"  Test Accuracy: {classification_results['Random Forest (Tuned)']['test_acc']:.4f}")
print(f"  F1-Score: {classification_results['Random Forest (Tuned)']['f1']:.4f}")
print("\nBest Regression Model: Gradient Boosting")
print(f"  Test R²: {regression_results['Gradient Boosting']['test_r2']:.4f}")
print(f"  RMSE: {regression_results['Gradient Boosting']['rmse']:.4f}")
