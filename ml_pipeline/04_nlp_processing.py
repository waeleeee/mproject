"""
Phase 4: NLP Module - Text Processing and Vectorization
This script processes the Rapport_Collecte text field using multiple vectorization approaches
and builds NLP-based classifiers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from gensim.models import Word2Vec, FastText
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("PHASE 4: NLP MODULE - TEXT PROCESSING AND VECTORIZATION")
print("=" * 80)

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n1. LOADING DATA")
print("-" * 80)

df = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/dataset_processed.csv')

# Load train/val/test splits
X_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_train.csv')
X_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_val.csv')
X_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/X_test.csv')

y_train = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_train.csv')['Categorie'].values
y_val = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_val.csv')['Categorie'].values
y_test = pd.read_csv('/home/ubuntu/eco-smart-classifier/data/y_test.csv')['Categorie'].values

# Get text data for the same indices
text_train = df.iloc[X_train.index]['Rapport_Collecte'].fillna('').values
text_val = df.iloc[X_val.index]['Rapport_Collecte'].fillna('').values
text_test = df.iloc[X_test.index]['Rapport_Collecte'].fillna('').values

print(f"Training texts: {len(text_train)}")
print(f"Validation texts: {len(text_val)}")
print(f"Test texts: {len(text_test)}")
print(f"\nSample text: {text_train[0][:100]}...")

# ============================================================================
# 2. TEXT PREPROCESSING
# ============================================================================

print("\n2. TEXT PREPROCESSING")
print("-" * 80)

# Initialize French stemmer
stemmer = SnowballStemmer('french')
french_stopwords = set(stopwords.words('french'))

# Add domain-specific stopwords
domain_stopwords = {'lot', 'déchet', 'déchets', 'collecte', 'site', 'masse', 'volume', 
                    'matériau', 'matériaux', 'état', 'général', 'poids', 'kg', 'l'}
french_stopwords.update(domain_stopwords)

def preprocess_text(text):
    """Preprocess text: lowercase, remove special chars, tokenize, remove stopwords, stem"""
    # Lowercase
    text = text.lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-zàâäçéèêëïîôöùûüœæ\s]', '', text)
    # Simple tokenization by splitting on whitespace
    tokens = text.split()
    # Remove stopwords and stem
    tokens = [stemmer.stem(token) for token in tokens if token not in french_stopwords and len(token) > 2]
    return tokens

def preprocess_text_string(text):
    """Preprocess text and return as string for vectorizers"""
    tokens = preprocess_text(text)
    return ' '.join(tokens)

print("Preprocessing texts...")
text_train_processed = [preprocess_text_string(text) for text in text_train]
text_val_processed = [preprocess_text_string(text) for text in text_val]
text_test_processed = [preprocess_text_string(text) for text in text_test]

print(f"Sample processed text: {text_train_processed[0][:100]}...")

# ============================================================================
# 3. BAG OF WORDS VECTORIZATION
# ============================================================================

print("\n3. BAG OF WORDS VECTORIZATION")
print("-" * 80)

bow_vectorizer = CountVectorizer(max_features=100, min_df=5, max_df=0.8)
X_train_bow = bow_vectorizer.fit_transform(text_train_processed)
X_val_bow = bow_vectorizer.transform(text_val_processed)
X_test_bow = bow_vectorizer.transform(text_test_processed)

print(f"BoW vocabulary size: {len(bow_vectorizer.get_feature_names_out())}")
print(f"BoW feature matrix shape: {X_train_bow.shape}")

# ============================================================================
# 4. TF-IDF VECTORIZATION
# ============================================================================

print("\n4. TF-IDF VECTORIZATION (with uni+bigrammes)")
print("-" * 80)

tfidf_vectorizer = TfidfVectorizer(max_features=100, min_df=5, max_df=0.8, 
                                   ngram_range=(1, 2), norm='l2')
X_train_tfidf = tfidf_vectorizer.fit_transform(text_train_processed)
X_val_tfidf = tfidf_vectorizer.transform(text_val_processed)
X_test_tfidf = tfidf_vectorizer.transform(text_test_processed)

print(f"TF-IDF vocabulary size: {len(tfidf_vectorizer.get_feature_names_out())}")
print(f"TF-IDF feature matrix shape: {X_train_tfidf.shape}")

# ============================================================================
# 5. WORD2VEC EMBEDDINGS
# ============================================================================

print("\n5. WORD2VEC EMBEDDINGS")
print("-" * 80)

# Tokenize for Word2Vec
text_train_tokens = [preprocess_text(text) for text in text_train]

# Train Word2Vec model
w2v_model = Word2Vec(sentences=text_train_tokens, vector_size=100, window=5, 
                     min_count=2, workers=4, sg=1)  # sg=1 for Skip-gram

print(f"Word2Vec vocabulary size: {len(w2v_model.wv)}")

# Create document vectors by averaging word vectors
def get_w2v_vector(tokens, model, vector_size=100):
    vectors = []
    for token in tokens:
        if token in model.wv:
            vectors.append(model.wv[token])
    if len(vectors) == 0:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)

text_val_tokens = [preprocess_text(text) for text in text_val]
text_test_tokens = [preprocess_text(text) for text in text_test]

X_train_w2v = np.array([get_w2v_vector(tokens, w2v_model) for tokens in text_train_tokens])
X_val_w2v = np.array([get_w2v_vector(tokens, w2v_model) for tokens in text_val_tokens])
X_test_w2v = np.array([get_w2v_vector(tokens, w2v_model) for tokens in text_test_tokens])

print(f"Word2Vec feature matrix shape: {X_train_w2v.shape}")

# ============================================================================
# 6. FASTTEXT EMBEDDINGS
# ============================================================================

print("\n6. FASTTEXT EMBEDDINGS")
print("-" * 80)

# Train FastText model
ft_model = FastText(sentences=text_train_tokens, vector_size=100, window=5, 
                    min_count=2, workers=4, sg=1)

print(f"FastText vocabulary size: {len(ft_model.wv)}")

X_train_ft = np.array([get_w2v_vector(tokens, ft_model) for tokens in text_train_tokens])
X_val_ft = np.array([get_w2v_vector(tokens, ft_model) for tokens in text_val_tokens])
X_test_ft = np.array([get_w2v_vector(tokens, ft_model) for tokens in text_test_tokens])

print(f"FastText feature matrix shape: {X_train_ft.shape}")

# ============================================================================
# 7. NLP CLASSIFIERS
# ============================================================================

print("\n7. NLP CLASSIFIERS")
print("-" * 80)

nlp_results = {}

# Define classifiers and vectorizations
classifiers_nlp = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'LinearSVC': LinearSVC(random_state=42, max_iter=2000),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
}

vectorizations = {
    'BoW': (X_train_bow, X_val_bow, X_test_bow),
    'TF-IDF': (X_train_tfidf, X_val_tfidf, X_test_tfidf),
    'Word2Vec': (X_train_w2v, X_val_w2v, X_test_w2v),
    'FastText': (X_train_ft, X_val_ft, X_test_ft)
}

# Train and evaluate
for vec_name, (X_tr, X_v, X_te) in vectorizations.items():
    print(f"\n{vec_name} Vectorization:")
    nlp_results[vec_name] = {}
    
    for clf_name, clf in classifiers_nlp.items():
        # Handle sparse matrices
        if hasattr(X_tr, 'toarray'):
            X_tr_dense = X_tr.toarray()
            X_v_dense = X_v.toarray()
            X_te_dense = X_te.toarray()
        else:
            X_tr_dense, X_v_dense, X_te_dense = X_tr, X_v, X_te
        
        # Skip Naive Bayes for embeddings (negative values not supported)
        if clf_name == 'Naive Bayes' and vec_name in ['Word2Vec', 'FastText']:
            continue
        
        # Train
        clf.fit(X_tr_dense, y_train)
        
        # Predict
        y_pred_test = clf.predict(X_te_dense)
        
        # Metrics
        test_acc = accuracy_score(y_test, y_pred_test)
        test_f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
        
        nlp_results[vec_name][clf_name] = {
            'accuracy': test_acc,
            'f1': test_f1,
            'model': clf
        }
        
        print(f"  {clf_name}: Accuracy={test_acc:.4f}, F1={test_f1:.4f}")

# ============================================================================
# 8. VECTORIZATION COMPARISON
# ============================================================================

print("\n8. VECTORIZATION COMPARISON")
print("-" * 80)

# Create comparison table
comparison_data = []
for vec_name, results in nlp_results.items():
    for clf_name, metrics in results.items():
        comparison_data.append({
            'Vectorization': vec_name,
            'Classifier': clf_name,
            'Accuracy': metrics['accuracy'],
            'F1-Score': metrics['f1']
        })

comparison_df = pd.DataFrame(comparison_data)
print("\nNLP Classification Results:")
print(comparison_df.to_string(index=False))

# Save comparison
comparison_df.to_csv('/home/ubuntu/eco-smart-classifier/data/nlp_comparison.csv', index=False)

# ============================================================================
# 9. VISUALIZATION
# ============================================================================

print("\n9. VISUALIZATION")
print("-" * 80)

# Plot accuracy by vectorization and classifier
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('NLP Classification Performance Comparison', fontsize=14, fontweight='bold')

# Accuracy
pivot_acc = comparison_df.pivot(index='Classifier', columns='Vectorization', values='Accuracy')
pivot_acc.plot(kind='bar', ax=axes[0], edgecolor='black')
axes[0].set_title('Accuracy by Vectorization Method')
axes[0].set_ylabel('Accuracy')
axes[0].set_xlabel('Classifier')
axes[0].legend(title='Vectorization', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[0].tick_params(axis='x', rotation=45)
axes[0].grid(True, alpha=0.3, axis='y')

# F1-Score
pivot_f1 = comparison_df.pivot(index='Classifier', columns='Vectorization', values='F1-Score')
pivot_f1.plot(kind='bar', ax=axes[1], edgecolor='black')
axes[1].set_title('F1-Score by Vectorization Method')
axes[1].set_ylabel('F1-Score')
axes[1].set_xlabel('Classifier')
axes[1].legend(title='Vectorization', bbox_to_anchor=(1.05, 1), loc='upper left')
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/home/ubuntu/eco-smart-classifier/notebooks/visualizations/13_nlp_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 13_nlp_comparison.png")
plt.close()

# ============================================================================
# 10. SAVE NLP MODELS
# ============================================================================

print("\n10. SAVING NLP MODELS")
print("-" * 80)

import pickle

# Save vectorizers
with open('/home/ubuntu/eco-smart-classifier/models/bow_vectorizer.pkl', 'wb') as f:
    pickle.dump(bow_vectorizer, f)
print("✓ Saved: bow_vectorizer.pkl")

with open('/home/ubuntu/eco-smart-classifier/models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)
print("✓ Saved: tfidf_vectorizer.pkl")

# Save embedding models
w2v_model.save('/home/ubuntu/eco-smart-classifier/models/w2v_model.bin')
print("✓ Saved: w2v_model.bin")

ft_model.save('/home/ubuntu/eco-smart-classifier/models/ft_model.bin')
print("✓ Saved: ft_model.bin")

# Save best NLP model (TF-IDF + Logistic Regression)
best_nlp_model = nlp_results['TF-IDF']['Logistic Regression']['model']
with open('/home/ubuntu/eco-smart-classifier/models/best_nlp_model.pkl', 'wb') as f:
    pickle.dump(best_nlp_model, f)
print("✓ Saved: best_nlp_model.pkl")

print("\n" + "=" * 80)
print("PHASE 4 COMPLETE: NLP text processing and vectorization finished!")
print("=" * 80)

# Find best model
best_row = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
print(f"\nBest NLP Model: {best_row['Vectorization']} + {best_row['Classifier']}")
print(f"  Accuracy: {best_row['Accuracy']:.4f}")
print(f"  F1-Score: {best_row['F1-Score']:.4f}")
