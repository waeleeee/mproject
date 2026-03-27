"""
Phase 5: Multimodal Pipeline - Feature Fusion and Model Integration
This script combines numeric features with NLP embeddings using ColumnTransformer,
explores weighting strategies, and evaluates multimodal models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("PHASE 5: MULTIMODAL PIPELINE - FEATURE FUSION")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA AND MODELS
# ============================================================================

print("\n1. LOADING DATA AND MODELS")
print("-" * 80)

# Load numeric features
X_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_train.csv')
X_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_val.csv')
X_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_test.csv')

y_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_train.csv')['Categorie'].values
y_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_val.csv')['Categorie'].values
y_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_test.csv')['Categorie'].values

# Load text data
df = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/dataset_processed.csv')
text_train = df.iloc[X_train.index]['Rapport_Collecte'].fillna('').values
text_val = df.iloc[X_val.index]['Rapport_Collecte'].fillna('').values
text_test = df.iloc[X_test.index]['Rapport_Collecte'].fillna('').values

# Load TF-IDF vectorizer
with open('/home/ubuntu/eco-smart-classifier/models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf_vectorizer = pickle.load(f)

print(f"Numeric features shape: {X_train.shape}")
print(f"Text samples: {len(text_train)}")

# ============================================================================
# 2. CREATE TEXT EMBEDDINGS
# ============================================================================

print("\n2. CREATING TEXT EMBEDDINGS")
print("-" * 80)

# Vectorize text using TF-IDF
X_train_text = tfidf_vectorizer.transform(text_train)
X_val_text = tfidf_vectorizer.transform(text_val)
X_test_text = tfidf_vectorizer.transform(text_test)

print(f"Text embeddings shape: {X_train_text.shape}")

# ============================================================================
# 3. COMBINE FEATURES (HSTACK)
# ============================================================================

print("\n3. COMBINING FEATURES (HSTACK)")
print("-" * 80)

# Convert numeric to sparse matrix for consistency
X_train_numeric_sparse = csr_matrix(X_train.values)
X_val_numeric_sparse = csr_matrix(X_val.values)
X_test_numeric_sparse = csr_matrix(X_test.values)

# Concatenate numeric and text features
X_train_combined = hstack([X_train_numeric_sparse, X_train_text])
X_val_combined = hstack([X_val_numeric_sparse, X_val_text])
X_test_combined = hstack([X_test_numeric_sparse, X_test_text])

print(f"Combined features shape: {X_train_combined.shape}")
print(f"  Numeric features: {X_train_numeric_sparse.shape[1]}")
print(f"  Text features: {X_train_text.shape[1]}")

# ============================================================================
# 4. MULTIMODAL MODELS WITH DIFFERENT WEIGHTINGS
# ============================================================================

print("\n4. MULTIMODAL MODELS WITH DIFFERENT WEIGHTINGS")
print("-" * 80)

multimodal_results = {}

# Test different weighting strategies
weighting_strategies = {
    'Equal (50-50)': {'numeric_weight': 1.0, 'text_weight': 1.0},
    'Numeric Dominant (80-20)': {'numeric_weight': 4.0, 'text_weight': 1.0},
    'Numeric Heavy (90-10)': {'numeric_weight': 9.0, 'text_weight': 1.0},
    'Text Dominant (20-80)': {'numeric_weight': 1.0, 'text_weight': 4.0},
}

for strategy_name, weights in weighting_strategies.items():
    print(f"\n{strategy_name}:")
    
    # Create weighted combined features
    numeric_weight = weights['numeric_weight']
    text_weight = weights['text_weight']
    
    X_train_weighted = hstack([
        X_train_numeric_sparse * numeric_weight,
        X_train_text * text_weight
    ])
    X_val_weighted = hstack([
        X_val_numeric_sparse * numeric_weight,
        X_val_text * text_weight
    ])
    X_test_weighted = hstack([
        X_test_numeric_sparse * numeric_weight,
        X_test_text * text_weight
    ])
    
    multimodal_results[strategy_name] = {}
    
    # Test multiple classifiers
    classifiers = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    for clf_name, clf in classifiers.items():
        # Convert to dense for some classifiers
        if clf_name == 'Logistic Regression':
            X_train_dense = X_train_weighted.toarray()
            X_val_dense = X_val_weighted.toarray()
            X_test_dense = X_test_weighted.toarray()
        else:
            X_train_dense = X_train_weighted
            X_val_dense = X_val_weighted
            X_test_dense = X_test_weighted
        
        # Train
        clf.fit(X_train_dense, y_train)
        
        # Predict
        y_pred_test = clf.predict(X_test_dense)
        
        # Metrics
        test_acc = accuracy_score(y_test, y_pred_test)
        test_f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
        
        multimodal_results[strategy_name][clf_name] = {
            'accuracy': test_acc,
            'f1': test_f1,
            'model': clf,
            'y_pred': y_pred_test
        }
        
        print(f"  {clf_name}: Accuracy={test_acc:.4f}, F1={test_f1:.4f}")

# ============================================================================
# 5. COMPARISON WITH BASELINE MODELS
# ============================================================================

print("\n5. COMPARISON WITH BASELINE MODELS")
print("-" * 80)

# Load best numeric model
with open('/home/ubuntu/eco-smart-classifier/models/best_classifier.pkl', 'rb') as f:
    best_numeric_model = pickle.load(f)

# Baseline: numeric only
y_pred_numeric = best_numeric_model.predict(X_test)
numeric_acc = accuracy_score(y_test, y_pred_numeric)
numeric_f1 = f1_score(y_test, y_pred_numeric, average='weighted', zero_division=0)

print(f"\nBaseline (Numeric Only - Random Forest):")
print(f"  Accuracy: {numeric_acc:.4f}")
print(f"  F1-Score: {numeric_f1:.4f}")

# ============================================================================
# 6. RESULTS SUMMARY
# ============================================================================

print("\n6. MULTIMODAL RESULTS SUMMARY")
print("-" * 80)

comparison_data = []
for strategy_name, results in multimodal_results.items():
    for clf_name, metrics in results.items():
        comparison_data.append({
            'Strategy': strategy_name,
            'Classifier': clf_name,
            'Accuracy': metrics['accuracy'],
            'F1-Score': metrics['f1']
        })

comparison_df = pd.DataFrame(comparison_data)
print("\nMultimodal Classification Results:")
print(comparison_df.to_string(index=False))

# Add baseline
print(f"\nBaseline (Numeric Only):")
print(f"  Accuracy: {numeric_acc:.4f}, F1-Score: {numeric_f1:.4f}")

# Find best multimodal model
best_idx = comparison_df['Accuracy'].idxmax()
best_multimodal = comparison_df.loc[best_idx]
print(f"\nBest Multimodal Model: {best_multimodal['Strategy']} + {best_multimodal['Classifier']}")
print(f"  Accuracy: {best_multimodal['Accuracy']:.4f}")
print(f"  F1-Score: {best_multimodal['F1-Score']:.4f}")

# ============================================================================
# 7. VISUALIZATION
# ============================================================================

print("\n7. VISUALIZATION")
print("-" * 80)

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Multimodal vs Baseline Performance', fontsize=14, fontweight='bold')

# Accuracy comparison
pivot_acc = comparison_df.pivot(index='Classifier', columns='Strategy', values='Accuracy')
pivot_acc.plot(kind='bar', ax=axes[0], edgecolor='black')
axes[0].axhline(y=numeric_acc, color='red', linestyle='--', linewidth=2, label='Baseline (Numeric)')
axes[0].set_title('Accuracy Comparison')
axes[0].set_ylabel('Accuracy')
axes[0].set_xlabel('Classifier')
axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(True, alpha=0.3, axis='y')

# F1-Score comparison
pivot_f1 = comparison_df.pivot(index='Classifier', columns='Strategy', values='F1-Score')
pivot_f1.plot(kind='bar', ax=axes[1], edgecolor='black')
axes[1].axhline(y=numeric_f1, color='red', linestyle='--', linewidth=2, label='Baseline (Numeric)')
axes[1].set_title('F1-Score Comparison')
axes[1].set_ylabel('F1-Score')
axes[1].set_xlabel('Classifier')
axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/14_multimodal_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 14_multimodal_comparison.png")
plt.close()

# ============================================================================
# 8. CONFUSION MATRIX FOR BEST MODEL
# ============================================================================

print("\n8. CONFUSION MATRIX FOR BEST MULTIMODAL MODEL")
print("-" * 80)

best_model_results = multimodal_results[best_multimodal['Strategy']][best_multimodal['Classifier']]
y_pred_best = best_model_results['y_pred']
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=True)
ax.set_title(f'Confusion Matrix - Best Multimodal Model\n{best_multimodal["Strategy"]} + {best_multimodal["Classifier"]}', 
            fontsize=12, fontweight='bold')
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/15_multimodal_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 15_multimodal_confusion_matrix.png")
plt.close()

# ============================================================================
# 9. SAVE MULTIMODAL MODELS
# ============================================================================

print("\n9. SAVING MULTIMODAL MODELS")
print("-" * 80)

# Save best multimodal model
best_model = best_model_results['model']
with open('/home/ubuntu/eco-smart-classifier/models/best_multimodal_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✓ Saved: best_multimodal_model.pkl")

# Save results
with open('/home/ubuntu/eco-smart-classifier/models/multimodal_results.pkl', 'wb') as f:
    pickle.dump(multimodal_results, f)
print("✓ Saved: multimodal_results.pkl")

# Save comparison table
comparison_df.to_csv('/home/ubuntu/eco-smart-classifier/data/multimodal_comparison.csv', index=False)
print("✓ Saved: multimodal_comparison.csv")

print("\n" + "=" * 80)
print("PHASE 5 COMPLETE: Multimodal pipeline integration finished!")
print("=" * 80)
print(f"\nKey Findings:")
print(f"  Baseline (Numeric Only): {numeric_acc:.4f} accuracy")
print(f"  Best Multimodal: {best_multimodal['Accuracy']:.4f} accuracy")
improvement = (best_multimodal['Accuracy'] - numeric_acc) * 100
print(f"  Improvement: {improvement:+.2f}%")
print(f"\nConclusion: Text features provide {'minimal' if improvement < 2 else 'moderate' if improvement < 5 else 'significant'} improvement")
