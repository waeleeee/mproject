"""
Phase 1: Exploratory Data Analysis and Preprocessing
This script performs comprehensive EDA, handles missing values, treats outliers,
and prepares the waste dataset for machine learning models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# ============================================================================
# 1. LOAD AND EXPLORE DATASET
# ============================================================================

print("=" * 80)
print("PHASE 1: DATA EXPLORATION AND PREPROCESSING")
print("=" * 80)

# Load dataset
df = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/dataset_ProjetML_2026.csv')

print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(f"Dataset shape: {df.shape}")
print(f"\nColumn names and types:")
print(df.dtypes)
print(f"\nFirst few rows:")
print(df.head())

# ============================================================================
# 2. MISSING VALUES ANALYSIS
# ============================================================================

print("\n2. MISSING VALUES ANALYSIS")
print("-" * 80)

missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
})
missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)
print(missing_data)

# ============================================================================
# 3. STATISTICAL SUMMARY
# ============================================================================

print("\n3. STATISTICAL SUMMARY OF NUMERIC FEATURES")
print("-" * 80)
print(df.describe())

# ============================================================================
# 4. CATEGORICAL FEATURES ANALYSIS
# ============================================================================

print("\n4. CATEGORICAL FEATURES ANALYSIS")
print("-" * 80)
print(f"\nCategorie (Target) distribution:")
print(df['Categorie'].value_counts(dropna=False))
print(f"\nSource distribution:")
print(df['Source'].value_counts(dropna=False))

# ============================================================================
# 5. OUTLIER DETECTION
# ============================================================================

print("\n5. OUTLIER DETECTION (IQR Method)")
print("-" * 80)

numeric_cols = ['Poids', 'Volume', 'Conductivite', 'Opacite', 'Rigidite', 'Prix_Revente']

for col in numeric_cols:
    if col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
        print(f"\n{col}:")
        print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
        print(f"  Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  Outliers detected: {len(outliers)}")

# ============================================================================
# 6. DATA PREPROCESSING
# ============================================================================

print("\n6. DATA PREPROCESSING")
print("-" * 80)

# Create a copy for preprocessing
df_processed = df.copy()

# 6.1 Handle missing values in numeric columns
print("\n6.1 Handling missing values in numeric columns...")

# Compare different imputation strategies
imputation_strategies = {
    'median': SimpleImputer(strategy='median'),
    'knn': KNNImputer(n_neighbors=5),
    'iterative': IterativeImputer(random_state=42, max_iter=10)
}

for strategy_name, imputer in imputation_strategies.items():
    df_test = df.copy()
    numeric_features = ['Poids', 'Volume', 'Conductivite', 'Opacite', 'Rigidite', 'Prix_Revente']
    df_test[numeric_features] = imputer.fit_transform(df_test[numeric_features])
    print(f"\n{strategy_name.upper()} Imputation - Missing values after:")
    print(df_test[numeric_features].isnull().sum())

# Use median imputation for simplicity (can be changed based on results)
numeric_features = ['Poids', 'Volume', 'Conductivite', 'Opacite', 'Rigidite', 'Prix_Revente']
imputer = SimpleImputer(strategy='median')
df_processed[numeric_features] = imputer.fit_transform(df_processed[numeric_features])

print(f"\nUsing MEDIAN imputation for numeric features")
print(f"Missing values after imputation:")
print(df_processed[numeric_features].isnull().sum())

# 6.2 Handle missing values in categorical columns
print("\n6.2 Handling missing values in categorical columns...")
print(f"Categorie missing: {df_processed['Categorie'].isnull().sum()}")
print(f"Source missing: {df_processed['Source'].isnull().sum()}")

# Fill categorical missing with 'Unknown'
df_processed['Source'] = df_processed['Source'].fillna('Unknown')
df_processed['Categorie'] = df_processed['Categorie'].fillna('Unknown')

print(f"After filling:")
print(f"Categorie missing: {df_processed['Categorie'].isnull().sum()}")
print(f"Source missing: {df_processed['Source'].isnull().sum()}")

# 6.3 Outlier treatment (capping)
print("\n6.3 Treating outliers using IQR capping...")
for col in numeric_features:
    Q1 = df_processed[col].quantile(0.25)
    Q3 = df_processed[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df_processed[col] = df_processed[col].clip(lower_bound, upper_bound)

print("Outliers capped to IQR bounds")

# 6.4 Feature normalization
print("\n6.4 Feature normalization/standardization...")
scaler = StandardScaler()
df_processed[numeric_features] = scaler.fit_transform(df_processed[numeric_features])
print("Numeric features standardized (mean=0, std=1)")

# 6.5 Encode categorical variables
print("\n6.5 Encoding categorical variables...")
le_source = LabelEncoder()
le_categorie = LabelEncoder()

df_processed['Source_encoded'] = le_source.fit_transform(df_processed['Source'])
df_processed['Categorie_encoded'] = le_categorie.fit_transform(df_processed['Categorie'])

print(f"Source classes: {dict(zip(le_source.classes_, le_source.transform(le_source.classes_)))}")
print(f"Categorie classes: {dict(zip(le_categorie.classes_, le_categorie.transform(le_categorie.classes_)))}")

# ============================================================================
# 7. TRAIN/VAL/TEST SPLIT
# ============================================================================

print("\n7. TRAIN/VAL/TEST SPLIT (70:15:15 with stratification)")
print("-" * 80)

# Separate features and target
X = df_processed[numeric_features + ['Source_encoded']]
y = df_processed['Categorie_encoded']

# First split: 70% train, 30% temp (val+test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# Second split: split temp into 50% val, 50% test (15% each of original)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Validation set size: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

print(f"\nClass distribution in training set:")
print(pd.Series(y_train).value_counts().sort_index())

# ============================================================================
# 8. SAVE PREPROCESSED DATA
# ============================================================================

print("\n8. SAVING PREPROCESSED DATA")
print("-" * 80)

# Save processed dataframe
df_processed.to_csv('/home/ubuntu/eco-smart-classifier/data/dataset_processed.csv', index=False)

# Save splits
X_train.to_csv('/home/ubuntu/eco-smart-classifier/data/X_train.csv', index=False)
X_val.to_csv('/home/ubuntu/eco-smart-classifier/data/X_val.csv', index=False)
X_test.to_csv('/home/ubuntu/eco-smart-classifier/data/X_test.csv', index=False)

y_train.to_csv('/home/ubuntu/eco-smart-classifier/data/y_train.csv', index=False, header=['Categorie'])
y_val.to_csv('/home/ubuntu/eco-smart-classifier/data/y_val.csv', index=False, header=['Categorie'])
y_test.to_csv('/home/ubuntu/eco-smart-classifier/data/y_test.csv', index=False, header=['Categorie'])

# Save encoders and scaler
import pickle
with open('/home/ubuntu/eco-smart-classifier/models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('/home/ubuntu/eco-smart-classifier/models/le_source.pkl', 'wb') as f:
    pickle.dump(le_source, f)
with open('/home/ubuntu/eco-smart-classifier/models/le_categorie.pkl', 'wb') as f:
    pickle.dump(le_categorie, f)

print("✓ Processed dataset saved to: dataset_processed.csv")
print("✓ Train/Val/Test splits saved")
print("✓ Encoders and scaler saved")

# ============================================================================
# 9. GENERATE VISUALIZATIONS
# ============================================================================

print("\n9. GENERATING VISUALIZATIONS")
print("-" * 80)

# Create visualization directory
import os
os.makedirs('/home/ubuntu/eco-smart-classifier/notebooks/visualizations', exist_ok=True)

# 9.1 Distribution plots for numeric features
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distribution of Numeric Features (Original Data)', fontsize=16, fontweight='bold')

numeric_cols_original = ['Poids', 'Volume', 'Conductivite', 'Opacite', 'Rigidite', 'Prix_Revente']
for idx, col in enumerate(numeric_cols_original):
    ax = axes[idx // 3, idx % 3]
    df[col].dropna().hist(bins=30, ax=ax, edgecolor='black', alpha=0.7)
    ax.set_title(f'{col}')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/01_numeric_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_numeric_distributions.png")
plt.close()

# 9.2 Category distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Categorical Features Distribution', fontsize=16, fontweight='bold')

df['Categorie'].value_counts().plot(kind='bar', ax=axes[0], color='skyblue', edgecolor='black')
axes[0].set_title('Waste Categories')
axes[0].set_xlabel('Category')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=45)

df['Source'].value_counts().plot(kind='bar', ax=axes[1], color='lightcoral', edgecolor='black')
axes[1].set_title('Collection Sources')
axes[1].set_xlabel('Source')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/02_categorical_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_categorical_distributions.png")
plt.close()

# 9.3 Missing values heatmap
fig, ax = plt.subplots(figsize=(10, 6))
missing_matrix = df.isnull().astype(int)
sns.heatmap(missing_matrix.iloc[:100], cbar=True, ax=ax, cmap='RdYlGn_r')
ax.set_title('Missing Values Heatmap (First 100 rows)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/03_missing_values_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_missing_values_heatmap.png")
plt.close()

# 9.4 Correlation heatmap
fig, ax = plt.subplots(figsize=(10, 8))
correlation_matrix = df[numeric_cols_original].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, square=True)
ax.set_title('Correlation Matrix of Numeric Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/04_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_correlation_heatmap.png")
plt.close()

# 9.5 Category by Source
fig, ax = plt.subplots(figsize=(12, 6))
category_source = pd.crosstab(df['Source'], df['Categorie'])
category_source.plot(kind='bar', ax=ax, edgecolor='black')
ax.set_title('Waste Categories by Collection Source', fontsize=14, fontweight='bold')
ax.set_xlabel('Source')
ax.set_ylabel('Count')
ax.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/05_category_by_source.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_category_by_source.png")
plt.close()

print("\n" + "=" * 80)
print("PHASE 1 COMPLETE: Data exploration and preprocessing finished successfully!")
print("=" * 80)
print("\nGenerated outputs:")
print("  - dataset_processed.csv (cleaned dataset)")
print("  - X_train.csv, X_val.csv, X_test.csv (feature splits)")
print("  - y_train.csv, y_val.csv, y_test.csv (target splits)")
print("  - Encoders and scaler saved for inference")
print("  - 5 visualization files generated")
