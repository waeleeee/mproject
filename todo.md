# Eco-Smart Classifier - Project TODO

## Phase 1: Data Engineering - EDA, Cleaning, and Feature Engineering
- [x] Load and explore dataset (dataset_ProjetML_2026.csv)
- [x] Perform exploratory data analysis (EDA) with visualizations
- [x] Handle missing values (Poids ~10%, other features)
- [x] Detect and treat outliers in Volume and other features
- [x] Implement feature normalization/standardization
- [x] Encode categorical variables (Source, Categorie)
- [x] Create train/val/test split (70:15:15 with stratification)
- [x] Generate data quality report

## Phase 2: Supervised Learning - Classification and Regression
- [x] Build waste category classifier (Papier/Plastique/Verre/Métal)
- [x] Implement multiple classification models (Logistic Regression, Random Forest, SVM, etc.)
- [x] Perform hyperparameter tuning with GridSearchCV/Optuna
- [x] Build price regression model (Prix_Revente prediction)
- [x] Generate confusion matrices and classification reports
- [x] Calculate SHAP values for feature importance
- [x] Compare model performance metrics

## Phase 3: Unsupervised Learning - Clustering
- [x] Implement K-Means clustering
- [x] Determine optimal clusters using Elbow Method
- [x] Perform PCA for 2D visualization
- [x] Visualize clusters in 2D space
- [x] Analyze cluster characteristics and patterns
- [x] Identify anomalies in waste data

## Phase 4: NLP Module - Text Processing
- [x] Tokenize and preprocess Rapport_Collecte text
- [x] Remove French stopwords
- [x] Implement stemming/lemmatization
- [x] Create Bag of Words vectorization
- [x] Implement TF-IDF vectorization with uni+bigrammes
- [x] Create Word2Vec embeddings
- [x] Create FastText embeddings
- [x] Compare vectorization approaches
- [x] Build NLP-based text classifier

## Phase 5: Multimodal Pipeline
- [x] Combine numeric features with text embeddings
- [x] Implement sparse matrix concatenation (hstack)
- [x] Build ColumnTransformer for reproducibility
- [x] Explore model stacking strategies
- [x] Test relative weighting of NLP vs numeric features
- [x] Evaluate multimodal model performance

## Phase 6: Web Application Development
- [x] Create data exploration dashboard with statistics
- [x] Build waste distribution visualizations (Poids, Volume, etc.)
- [x] Create category breakdown by Source
- [x] Implement manual prediction interface (sliders for input)
- [x] Build real-time category prediction display
- [x] Implement price estimation display
- [x] Create NLP assistant for text-based predictions
- [x] Build model performance comparison dashboard
- [x] Add interactive data filtering and search

## Phase 7: MLOps Integration
- [ ] Setup DVC for data versioning
- [ ] Configure MLflow for experiment tracking
- [ ] Log at least 5 experiments to MLflow
- [ ] Register best model to Model Registry
- [ ] Create DVC pipeline (dvc.yaml)
- [ ] Implement pytest unit tests (coverage ≥ 70%)
- [ ] Setup GitHub Actions CI/CD
- [ ] Create Dockerfile for containerization
- [ ] Implement monitoring with Evidently AI
- [ ] Setup FastAPI endpoint for predictions

## Phase 8: Final Deliverables
- [ ] Create comprehensive technical report (max 20 pages)
- [ ] Document all data cleaning decisions
- [ ] Justify model choices and tuning strategies
- [ ] Document NLP pipeline and vectorization comparison
- [ ] Document MLOps setup and monitoring
- [ ] Create PROMPTS.md documenting AI interactions
- [ ] Prepare README with 3-command replay instructions
- [ ] Generate presentation slides
- [ ] Test API endpoint functionality
- [ ] Verify application deployment

## Additional Features
- [ ] Bonus: Implement Sentence Transformers (CamemBERT)
- [ ] Bonus: Setup Grafana + Prometheus monitoring
- [ ] Bonus: SHAP analysis for multimodal model
- [ ] Bonus: Deploy to cloud platform (Hugging Face Spaces, Railway, etc.)
