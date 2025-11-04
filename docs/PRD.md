# Product Requirements Document (PRD)
## Text Categorization, Clustering, and Classification System

---

## 1. Executive Summary

### 1.1 Overview
This document outlines the requirements for developing a text categorization system that demonstrates unsupervised clustering and supervised classification techniques. The system will process text sentences, apply machine learning algorithms, and provide comparative analysis of clustering versus classification approaches.

### 1.2 Objectives
- Build a complete pipeline for text preprocessing, vectorization, and normalization
- Implement K-means clustering for unsupervised category discovery
- Implement KNN classification for supervised category prediction
- Provide comparative analysis between unsupervised and supervised learning approaches
- Deliver insights into category distinctions and model performance

### 1.3 Success Criteria
- Successfully categorize 30-50 sentences into three distinct categories
- Achieve clustering purity > 70% for K-means results
- Achieve classification accuracy > 80% for KNN predictions
- Generate clear visualizations and performance metrics
- Provide actionable insights about feature importance and model behavior

---

## 2. Product Scope

### 2.1 In Scope
- Dataset creation and manual labeling (Sports, Politics, Technology)
- Text preprocessing pipeline (cleaning, tokenization, normalization)
- Vector representation using TF-IDF or embeddings
- K-means clustering implementation (k=3)
- KNN classification implementation
- Performance evaluation and comparison metrics
- Visualization of results and cluster characteristics
- Documentation of findings and insights

### 2.2 Out of Scope
- Deep learning models (neural networks, transformers)
- Multi-label classification
- Real-time streaming data processing
- Production deployment infrastructure
- API development
- User authentication or access control
- Categories beyond Sports, Politics, and Technology

---

## 3. Functional Requirements

### 3.1 Dataset Management

#### 3.1.1 Data Collection
**Requirement ID:** FR-1.1  
**Description:** System must support creation or import of 30-50 short sentences  
**Acceptance Criteria:**
- Minimum 10 sentences per category (Sports, Politics, Technology)
- Each sentence length between 5-30 words
- Sentences clearly represent their respective categories
- Support manual entry or CSV import

#### 3.1.2 Manual Labeling
**Requirement ID:** FR-1.2  
**Description:** System must allow manual assignment of category labels  
**Acceptance Criteria:**
- Labels: A (Sports), B (Politics), C (Technology)
- One label per sentence (single-label classification)
- Labels stored with corresponding sentences
- Support for label editing and correction

#### 3.1.3 Data Storage
**Requirement ID:** FR-1.3  
**Description:** System must maintain structured dataset with all components  
**Acceptance Criteria:**
- Store original sentence text
- Store assigned category label (A, B, C)
- Store preprocessed text
- Store normalized vector representation
- Support export to CSV/JSON formats

### 3.2 Text Preprocessing

#### 3.2.1 Text Cleaning
**Requirement ID:** FR-2.1  
**Description:** System must clean raw text data  
**Acceptance Criteria:**
- Convert all text to lowercase
- Remove punctuation marks
- Remove special characters
- Remove extra whitespace
- Preserve sentence meaning and key terms

#### 3.2.2 Tokenization
**Requirement ID:** FR-2.2  
**Description:** System must tokenize sentences into words  
**Acceptance Criteria:**
- Split sentences on whitespace
- Handle contractions appropriately
- Produce list of tokens per sentence
- Support customizable tokenization rules

#### 3.2.3 Text Normalization (Optional)
**Requirement ID:** FR-2.3  
**Description:** System should support stopword removal and lemmatization  
**Acceptance Criteria:**
- Remove common stopwords (the, is, at, etc.)
- Apply lemmatization to reduce words to base form
- Configurable on/off toggle for comparison
- Document impact on performance

### 3.3 Vectorization

#### 3.3.1 TF-IDF Vectorization
**Requirement ID:** FR-3.1  
**Description:** System must convert text to TF-IDF vectors  
**Acceptance Criteria:**
- Calculate term frequency (TF) for each term
- Calculate inverse document frequency (IDF)
- Generate TF-IDF matrix for all sentences
- Support configurable parameters (max_features, ngram_range)

#### 3.3.2 Alternative Vectorization (Optional)
**Requirement ID:** FR-3.2  
**Description:** System may support sentence embeddings as alternative  
**Acceptance Criteria:**
- Support pre-trained embedding models
- Generate fixed-length vectors per sentence
- Allow comparison between TF-IDF and embeddings
- Document performance differences

#### 3.3.3 Vector Normalization
**Requirement ID:** FR-3.3  
**Description:** System must normalize vectors to uniform scale  
**Acceptance Criteria:**
- Apply z-score normalization (standardization)
- Alternatively support min-max scaling
- Ensure mean ≈ 0 and standard deviation ≈ 1
- Apply same normalization to training and test data

### 3.4 K-means Clustering

#### 3.4.1 Cluster Generation
**Requirement ID:** FR-4.1  
**Description:** System must perform K-means clustering with k=3  
**Acceptance Criteria:**
- Initialize with k=3 clusters
- Assign cluster labels D, E, F
- Support multiple random initializations
- Converge within reasonable iterations (< 300)

#### 3.4.2 Cluster Evaluation
**Requirement ID:** FR-4.2  
**Description:** System must evaluate clustering performance  
**Acceptance Criteria:**
- Calculate clustering purity
- Calculate clustering accuracy (optimal mapping)
- Generate confusion matrix (A/B/C vs D/E/F)
- Identify misclassified sentences

#### 3.4.3 Cluster Analysis
**Requirement ID:** FR-4.3  
**Description:** System must analyze cluster characteristics  
**Acceptance Criteria:**
- Identify top 10 keywords per cluster
- Calculate cluster centroids
- Measure intra-cluster similarity
- Measure inter-cluster separation
- Generate cluster visualization (2D/3D projection)

### 3.5 KNN Classification

#### 3.5.1 New Dataset Generation
**Requirement ID:** FR-5.1  
**Description:** System must support creation of new test sentences  
**Acceptance Criteria:**
- Generate or import K new sentences (K ≥ 15)
- Sentences similar to original categories
- Assign cluster-based labels using K-means results
- Preprocess and vectorize using same pipeline

#### 3.5.2 KNN Training
**Requirement ID:** FR-5.2  
**Description:** System must train KNN classifier  
**Acceptance Criteria:**
- Train on original dataset vectors
- Use K-means cluster labels (D, E, F) as targets
- Support configurable k value (number of neighbors)
- Support multiple distance metrics (Euclidean, cosine)

#### 3.5.3 KNN Prediction
**Requirement ID:** FR-5.3  
**Description:** System must predict categories for new sentences  
**Acceptance Criteria:**
- Predict cluster label for each new sentence
- Calculate prediction confidence scores
- Support batch prediction
- Return predicted labels and distances

#### 3.5.4 KNN Evaluation
**Requirement ID:** FR-5.4  
**Description:** System must evaluate KNN performance  
**Acceptance Criteria:**
- Calculate prediction accuracy
- Generate classification report (precision, recall, F1)
- Create confusion matrix
- Analyze prediction errors
- Compare with K-means cluster assignments

### 3.6 Comparative Analysis

#### 3.6.1 Method Comparison
**Requirement ID:** FR-6.1  
**Description:** System must compare unsupervised vs supervised approaches  
**Acceptance Criteria:**
- Side-by-side performance metrics
- Visualize category-cluster alignment
- Highlight strengths and weaknesses
- Document when each method performs better

#### 3.6.2 Feature Importance
**Requirement ID:** FR-6.2  
**Description:** System must identify important features  
**Acceptance Criteria:**
- Rank features by discriminative power
- Show category-specific keywords
- Identify overlapping vocabulary
- Explain misclassification causes

---

## 4. Non-Functional Requirements

### 4.1 Performance
**Requirement ID:** NFR-1  
**Requirements:**
- Preprocessing pipeline completes in < 5 seconds for 50 sentences
- K-means clustering completes in < 10 seconds
- KNN prediction completes in < 1 second for 20 test sentences
- Support datasets up to 1000 sentences without performance degradation

### 4.2 Usability
**Requirement ID:** NFR-2  
**Requirements:**
- Clear documentation for all steps
- Intuitive parameter configuration
- Informative error messages
- Visualizations easy to interpret
- Markdown analysis reports or script-based interface

### 4.3 Maintainability
**Requirement ID:** NFR-3  
**Requirements:**
- Modular code structure (separate preprocessing, clustering, classification)
- Well-commented code
- Unit tests for core functions
- Version control with Git
- Dependencies documented in requirements.txt

### 4.4 Reproducibility
**Requirement ID:** NFR-4  
**Requirements:**
- Fixed random seeds for consistent results
- All parameters documented
- Dataset included or generated deterministically
- Results reproducible across runs
- Environment specifications provided

### 4.5 Extensibility
**Requirement ID:** NFR-5  
**Requirements:**
- Easy to add new categories
- Support different vectorization methods
- Allow different clustering algorithms
- Support different classification algorithms
- Configurable pipeline stages

### 4.6 Error Handling and Resilience
**Requirement ID:** NFR-6  
**Requirements:**
- All modules implement structured error handling
- Partial results saved before critical failures
- Graceful degradation for non-critical errors
- Clear error messages with actionable guidance
- All exceptions logged with full context

### 4.7 Logging and Observability
**Requirement ID:** NFR-7  
**Requirements:**
- Structured logging across all modules
- Timestamped log files with rotation
- Configurable log levels (DEBUG, INFO, WARNING, ERROR)
- Performance metrics logged for each pipeline stage
- Separate loggers for different concerns (data, models, evaluation)

---

## 5. System Architecture

### 5.1 Architecture Pattern

#### 5.1.1 Overall Structure
**Requirement ID:** ARCH-1  
**Description:** System will follow a modular library architecture with notebook and CLI interfaces

**Architecture Type:** Modular Python Package with Multiple Interfaces

The system consists of:
1. **Core Library (`text_categorizer/`)**: Reusable Python package with well-defined modules
2. **Markdown Analysis Reports**: Markdown files for detailed analysis and visualization
3. **CLI Interface**: Command-line script for batch processing and automation
4. **Configuration Layer**: External configuration files for reproducibility

#### 5.1.2 Module Structure
```
text_categorizer/
├── __init__.py
├── config.py              # Configuration management
├── data/
│   ├── __init__.py
│   ├── loader.py          # Data loading and validation
│   └── storage.py         # Data persistence
├── preprocessing/
│   ├── __init__.py
│   ├── cleaner.py         # Text cleaning
│   ├── tokenizer.py       # Tokenization
│   └── normalizer.py      # Text normalization
├── vectorization/
│   ├── __init__.py
│   ├── tfidf.py           # TF-IDF vectorizer
│   ├── embeddings.py      # Sentence embeddings
│   └── scaler.py          # Vector normalization
├── models/
│   ├── __init__.py
│   ├── kmeans.py          # K-means clustering
│   └── knn.py             # KNN classification
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py         # Performance metrics
│   └── analysis.py        # Comparative analysis
├── visualization/
│   ├── __init__.py
│   ├── clusters.py        # Cluster visualization
│   └── performance.py     # Performance charts
└── utils/
    ├── __init__.py
    ├── logger.py          # Logging utilities
    └── exceptions.py      # Custom exceptions


├── run_pipeline.py        # CLI interface
└── generate_report.py     # Report generation

config/
├── default_config.yaml    # Default parameters
└── experiment_config.yaml # Custom experiments

data/
├── raw/                   # Original datasets
├── processed/             # Preprocessed data
├── vectors/               # Vectorized data
└── results/               # Model outputs

logs/                      # Application logs
tests/                     # Unit and integration tests
requirements.txt
README.md
setup.py
```

#### 5.1.3 Architectural Principles
1. **Separation of Concerns**: Each module handles one aspect of the pipeline
2. **Dependency Injection**: Configuration and dependencies passed explicitly
3. **Interface Contracts**: Well-defined inputs/outputs for each module
4. **Stateless Operations**: Functions don't maintain state between calls
5. **Fail-Fast**: Validate inputs early and raise clear exceptions

### 5.2 Data Flow Architecture

#### 5.2.1 Pipeline Overview
```
[Raw Text Input]
      ↓
[Data Loader & Validator]
      ↓
[Text Preprocessing] → [Cached: preprocessed.csv]
      ↓
[Tokenization]
      ↓
[Vectorization] → [Cached: vectors.npz]
      ↓
[Normalization] → [Cached: normalized_vectors.npz]
      ↓
   ┌──┴──┐
   ↓     ↓
[K-means] [KNN Training]
   ↓     ↓
[Cluster Analysis] [KNN Prediction]
   ↓     ↓
[Evaluation & Visualization]
      ↓
[Results & Reports] → [Saved: results/]
```

#### 5.2.2 Data Flow Details

**Stage 1: Data Loading**
- Input: CSV/JSON file or list of sentences
- Processing: Validation, duplicate detection
- Output: pandas DataFrame with columns [id, text, label]
- Caching: data/raw/dataset.csv

**Stage 2: Preprocessing**
- Input: DataFrame from Stage 1
- Processing: Cleaning, tokenization, normalization
- Output: DataFrame with additional [cleaned_text, tokens] columns
- Caching: data/processed/preprocessed.csv
- Cache Strategy: Skip if exists and timestamp newer than input

**Stage 3: Vectorization**
- Input: Preprocessed DataFrame
- Processing: TF-IDF or embedding generation
- Output: Sparse or dense matrix (n_samples × n_features)
- Caching: data/vectors/tfidf_vectors.npz + vocabulary.json
- Cache Strategy: Recompute only if preprocessing cache updated

**Stage 4: Normalization**
- Input: Raw vectors from Stage 3
- Processing: StandardScaler or MinMaxScaler
- Output: Normalized numpy array + fitted scaler object
- Caching: data/vectors/normalized_vectors.npz + scaler.pkl
- Cache Strategy: Always fresh (fast operation)

**Stage 5: Modeling**
- Input: Normalized vectors
- Processing: K-means clustering or KNN training
- Output: Cluster assignments or trained model
- Caching: data/results/kmeans_model.pkl, knn_model.pkl
- Cache Strategy: Always recompute (for reproducibility)

**Stage 6: Evaluation**
- Input: Model predictions + ground truth labels
- Processing: Metric calculation, visualization generation
- Output: Metrics dictionary + plot files
- Caching: data/results/metrics.json + plots/*.png

#### 5.2.3 Caching Strategy
**Requirement ID:** ARCH-2  
**Requirements:**
- All intermediate outputs cached to disk by default
- Cache invalidation based on input file timestamps
- Optional `--no-cache` flag to force recomputation
- Cache location configurable via config file
- Clear cache utility provided

### 5.3 Configuration Management

#### 5.3.1 Configuration Strategy
**Requirement ID:** ARCH-3  
**Description:** All parameters externalized in YAML configuration files

**Configuration File Structure (config.yaml):**
```yaml
# Project metadata
project:
  name: "text_categorization"
  version: "1.0.0"
  random_seed: 42

# Data configuration
data:
  input_file: "data/raw/sentences.csv"
  categories:
    - "Sports"
    - "Politics"
    - "Technology"
  test_size: 0.2
  min_sentence_length: 5
  max_sentence_length: 30

# Preprocessing configuration
preprocessing:
  lowercase: true
  remove_punctuation: true
  remove_stopwords: false
  apply_lemmatization: false
  stopwords_language: "english"

# Vectorization configuration
vectorization:
  method: "tfidf"  # Options: tfidf, embeddings
  tfidf:
    max_features: 300
    ngram_range: [1, 2]
    min_df: 1
    max_df: 0.9
  embeddings:
    model: "sentence-transformers/all-MiniLM-L6-v2"
  normalization:
    method: "standard"  # Options: standard, minmax

# K-means configuration
kmeans:
  n_clusters: 3
  n_init: 10
  max_iter: 300
  algorithm: "lloyd"
  cluster_labels: ["D", "E", "F"]

# KNN configuration
knn:
  n_neighbors: 5
  metric: "euclidean"  # Options: euclidean, cosine, manhattan
  weights: "distance"  # Options: uniform, distance

# Evaluation configuration
evaluation:
  metrics:
    - "accuracy"
    - "precision"
    - "recall"
    - "f1_score"
    - "purity"
  top_n_features: 10

# Visualization configuration
visualization:
  plot_format: "png"  # Options: png, svg, pdf
  dpi: 300
  figsize: [12, 8]
  dimensionality_reduction: "tsne"  # Options: pca, tsne, umap

# Logging configuration
logging:
  level: "INFO"  # Options: DEBUG, INFO, WARNING, ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "logs/pipeline.log"
  console: true

# Caching configuration
caching:
  enabled: true
  cache_dir: "data/cache"
  invalidate_on_config_change: true
```

#### 5.3.2 Configuration Loading
**Priority Order:**
1. Command-line arguments (highest priority)
2. Environment variables
3. Experiment-specific config file
4. Default config file (lowest priority)

**Example Usage:**
```python
from text_categorizer.config import Config

# Load default configuration
config = Config.load("config/default_config.yaml")

# Override with experiment config
config.update("config/experiment_config.yaml")

# Override specific parameter
config.set("kmeans.n_clusters", 4)
```

### 5.4 Error Handling and Logging

#### 5.4.1 Logging Strategy
**Requirement ID:** ARCH-4  
**Requirements:**
- Structured logging using Python's `logging` module
- Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL
- Dual output: console (INFO+) and file (DEBUG+)
- Timestamped log files: `logs/pipeline_YYYYMMDD_HHMMSS.log`
- Separate loggers for each module
- Performance logging for each pipeline stage

**Log Format:**
```
2025-11-04 10:23:45,123 - text_categorizer.preprocessing - INFO - Preprocessing 45 sentences
2025-11-04 10:23:45,456 - text_categorizer.vectorization - INFO - Generated TF-IDF vectors: (45, 300)
2025-11-04 10:23:46,789 - text_categorizer.models.kmeans - INFO - K-means converged in 12 iterations
2025-11-04 10:23:47,012 - text_categorizer.evaluation - INFO - Clustering purity: 0.756
```

#### 5.4.2 Exception Handling Strategy
**Requirement ID:** ARCH-5  
**Requirements:**

**Custom Exception Hierarchy:**
```python
class TextCategorizerError(Exception):
    """Base exception for all custom errors"""

class DataError(TextCategorizerError):
    """Data loading, validation, or format errors"""

class PreprocessingError(TextCategorizerError):
    """Text preprocessing errors"""

class VectorizationError(TextCategorizerError):
    """Vectorization or normalization errors"""

class ModelError(TextCategorizerError):
    """Model training or prediction errors"""

class ConfigurationError(TextCategorizerError):
    """Configuration loading or validation errors"""
```

**Error Handling Patterns:**

1. **Validation Errors** (Fail-Fast):
   - Validate inputs at module boundaries
   - Raise descriptive exceptions immediately
   - Include problematic values in error messages

2. **Recoverable Errors** (Log and Continue):
   - Skip malformed sentences with warning
   - Use default values for missing optional parameters
   - Log warnings but continue processing

3. **Critical Errors** (Fail with Context):
   - Save partial results before failing
   - Include full stack trace in log file
   - Provide recovery suggestions in error message

**Example:**
```python
try:
    vectors = vectorizer.transform(sentences)
except VectorizationError as e:
    logger.error(f"Vectorization failed: {e}")
    logger.info("Attempting to use cached vectors")
    vectors = load_cached_vectors()
    if vectors is None:
        logger.critical("No cached vectors available. Aborting.")
        raise
```

#### 5.4.3 Logging Best Practices
- **DEBUG**: Detailed diagnostic information (variable values, loop iterations)
- **INFO**: Progress updates, stage completions, key metrics
- **WARNING**: Recoverable issues, deprecated features, suboptimal configurations
- **ERROR**: Handled exceptions, failed operations with fallbacks
- **CRITICAL**: Unrecoverable errors, system failures

### 5.5 Module Interfaces (Contracts)

#### 5.5.1 Data Loading Module
```python
def load_dataset(
    filepath: str,
    validate: bool = True
) -> pd.DataFrame:
    """
    Load and validate dataset from file.
    
    Args:
        filepath: Path to CSV/JSON file
        validate: Whether to validate data format
    
    Returns:
        DataFrame with columns: [id, text, label]
    
    Raises:
        DataError: If file not found or invalid format
    """

def validate_dataset(
    df: pd.DataFrame,
    categories: list[str]
) -> tuple[bool, list[str]]:
    """
    Validate dataset format and content.
    
    Args:
        df: Input DataFrame
        categories: Expected category labels
    
    Returns:
        (is_valid, error_messages)
    """
```

#### 5.5.2 Preprocessing Module
```python
def clean_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = True
) -> str:
    """
    Clean raw text.
    
    Args:
        text: Raw input text
        lowercase: Convert to lowercase
        remove_punctuation: Remove punctuation marks
    
    Returns:
        Cleaned text string
    
    Raises:
        PreprocessingError: If text is empty or invalid
    """

def preprocess_dataset(
    df: pd.DataFrame,
    config: dict
) -> pd.DataFrame:
    """
    Preprocess entire dataset.
    
    Args:
        df: DataFrame with 'text' column
        config: Preprocessing configuration
    
    Returns:
        DataFrame with added columns: [cleaned_text, tokens]
    """
```

#### 5.5.3 Vectorization Module
```python
def create_vectorizer(
    method: str,
    config: dict
) -> BaseVectorizer:
    """
    Create vectorizer instance.
    
    Args:
        method: 'tfidf' or 'embeddings'
        config: Vectorization parameters
    
    Returns:
        Configured vectorizer object
    
    Raises:
        VectorizationError: If method unsupported
    """

def vectorize_and_normalize(
    texts: list[str],
    vectorizer: BaseVectorizer,
    scaler: Optional[BaseScaler] = None
) -> tuple[np.ndarray, BaseVectorizer, BaseScaler]:
    """
    Vectorize and normalize text data.
    
    Args:
        texts: List of preprocessed text strings
        vectorizer: Fitted or unfitted vectorizer
        scaler: Optional fitted scaler for normalization
    
    Returns:
        (normalized_vectors, fitted_vectorizer, fitted_scaler)
        - normalized_vectors: shape (n_samples, n_features)
    """
```

#### 5.5.4 Clustering Module
```python
def run_kmeans(
    vectors: np.ndarray,
    n_clusters: int,
    config: dict
) -> tuple[np.ndarray, KMeans, dict]:
    """
    Run K-means clustering.
    
    Args:
        vectors: Normalized feature vectors (n_samples, n_features)
        n_clusters: Number of clusters
        config: K-means configuration
    
    Returns:
        (cluster_labels, fitted_model, cluster_info)
        - cluster_labels: shape (n_samples,)
        - cluster_info: dict with centroids, inertia, iterations
    """

def analyze_clusters(
    vectors: np.ndarray,
    cluster_labels: np.ndarray,
    feature_names: list[str],
    top_n: int = 10
) -> dict:
    """
    Analyze cluster characteristics.
    
    Args:
        vectors: Feature vectors
        cluster_labels: Assigned cluster labels
        feature_names: Names of features
        top_n: Number of top features per cluster
    
    Returns:
        Dict with cluster analysis:
        {
            'top_features': {cluster_id: [features]},
            'cluster_sizes': [sizes],
            'intra_cluster_distances': [distances],
            'inter_cluster_distances': matrix
        }
    """
```

#### 5.5.5 Classification Module
```python
def train_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict
) -> KNeighborsClassifier:
    """
    Train KNN classifier.
    
    Args:
        X_train: Training vectors (n_samples, n_features)
        y_train: Training labels (n_samples,)
        config: KNN configuration
    
    Returns:
        Fitted KNN classifier
    """

def predict_knn(
    model: KNeighborsClassifier,
    X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Predict using KNN classifier.
    
    Args:
        model: Fitted KNN classifier
        X_test: Test vectors (n_samples, n_features)
    
    Returns:
        (predictions, probabilities)
        - predictions: shape (n_samples,)
        - probabilities: shape (n_samples, n_classes)
    """
```

#### 5.5.6 Evaluation Module
```python
def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_names: list[str]
) -> dict[str, float]:
    """
    Calculate evaluation metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        metric_names: List of metric names to calculate
    
    Returns:
        Dict mapping metric names to values
    """

def compare_methods(
    clustering_results: dict,
    classification_results: dict
) -> pd.DataFrame:
    """
    Compare clustering vs classification performance.
    
    Args:
        clustering_results: K-means results and metrics
        classification_results: KNN results and metrics
    
    Returns:
        Comparison DataFrame with side-by-side metrics
    """
```

#### 5.5.7 Visualization Module
```python
def plot_clusters(
    vectors: np.ndarray,
    labels: np.ndarray,
    method: str = 'tsne',
    config: dict = None
) -> plt.Figure:
    """
    Visualize clusters in 2D space.
    
    Args:
        vectors: High-dimensional vectors
        labels: Cluster or category labels
        method: Dimensionality reduction method
        config: Visualization configuration
    
    Returns:
        Matplotlib figure object
    """

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str]
) -> plt.Figure:
    """
    Plot confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: Label names for axes
    
    Returns:
        Matplotlib figure object
    """
```

---

## 6. Technical Specifications

### 6.1 Technology Stack
- **Language:** Python 3.8+
- **Core Libraries:**
  - scikit-learn (clustering, classification, preprocessing)
  - pandas (data manipulation)
  - numpy (numerical operations)
  - nltk or spacy (NLP preprocessing)
- **Visualization:**
  - matplotlib
  - seaborn
  - plotly (optional, for interactive plots)
- **Development Environment:**
  - Git for version control

### 5.2 Data Formats
- **Input:** CSV, JSON, or text files
- **Internal:** Pandas DataFrames, NumPy arrays
- **Output:** CSV, JSON, PNG/SVG (visualizations)

### 5.3 Key Parameters
- **TF-IDF:** max_features=100-500, ngram_range=(1,2)
- **K-means:** n_clusters=3, n_init=10, max_iter=300
- **KNN:** n_neighbors=3-7, metric='euclidean' or 'cosine'
- **Normalization:** StandardScaler or MinMaxScaler

---

## 6. User Stories

### 6.1 Data Scientist
**As a** data scientist  
**I want to** compare unsupervised and supervised learning approaches  
**So that** I can understand when to use each method

### 6.2 ML Student
**As a** machine learning student  
**I want to** see step-by-step text processing and modeling  
**So that** I can learn practical NLP and ML techniques

### 6.3 Researcher
**As a** researcher  
**I want to** analyze how text features distinguish categories  
**So that** I can understand category-defining characteristics

---

## 7. Deliverables

### 7.1 Code Deliverables
1. Data collection and preprocessing module
2. Vectorization and normalization module
3. K-means clustering implementation
4. KNN classification implementation
5. Evaluation and visualization module
6. Main execution script and Markdown analysis reports

### 7.2 Documentation Deliverables
1. README with setup instructions
2. Requirements.txt with dependencies
3. API documentation for key functions
4. Results report with findings and insights

### 7.3 Data Deliverables
1. Original dataset (30-50 sentences with labels)
2. Preprocessed dataset
3. Vectorized dataset
4. Test dataset for KNN
5. Results files (metrics, confusion matrices)

### 7.4 Visualization Deliverables
1. Cluster visualization (2D/3D scatter plot)
2. Confusion matrices (K-means vs original, KNN vs K-means)
3. Feature importance charts
4. Performance comparison charts

---

## 9. Success Metrics

### 8.1 Model Performance Metrics
- **K-means Clustering Purity:** > 70%
- **K-means Clustering Accuracy:** > 65%
- **KNN Classification Accuracy:** > 80%
- **KNN Precision/Recall/F1:** > 0.75 average

### 8.2 Data Quality Metrics
- **Category Balance:** Each category 30-40% of dataset
- **Sentence Quality:** < 5% ambiguous sentences
- **Vector Sparsity:** < 90% zero values in TF-IDF

### 8.3 Process Metrics
- **Execution Time:** Complete pipeline < 30 seconds
- **Code Coverage:** > 70% unit test coverage
- **Documentation:** All functions documented

---

## 9. Risks and Mitigation

### 9.1 Risk: Insufficient Category Separation
**Probability:** Medium  
**Impact:** High  
**Mitigation:**
- Carefully select sentences with distinct vocabulary
- Review TF-IDF features for category overlap
- Consider alternative vectorization if needed

### 9.2 Risk: Poor Clustering Performance
**Probability:** Medium  
**Impact:** Medium  
**Mitigation:**
- Try multiple K-means initializations
- Experiment with different normalization techniques
- Consider dimensionality reduction (PCA) if needed

### 9.3 Risk: Overfitting in KNN
**Probability:** Low  
**Impact:** Medium  
**Mitigation:**
- Cross-validation for k selection
- Ensure sufficient test dataset size
- Use distance weighting

### 9.4 Risk: Ambiguous Sentences
**Probability:** Medium  
**Impact:** Low  
**Mitigation:**
- Careful manual review of sentences
- Remove or relabel ambiguous cases
- Document edge cases

---

## 10. Timeline and Milestones

### Phase 1: Architecture & Setup (Week 1)
- **Milestone 1.1:** Project structure and module skeleton created
- **Milestone 1.2:** Configuration management implemented
- **Milestone 1.3:** Logging and error handling framework in place
- **Milestone 1.4:** Basic unit test structure established

### Phase 2: Data Pipeline (Week 2)
- **Milestone 2.1:** Data loading and validation module complete
- **Milestone 2.2:** Preprocessing pipeline implemented and tested
- **Milestone 2.3:** Vectorization module with caching complete
- **Milestone 2.4:** Dataset created and labeled (30-50 sentences)

### Phase 3: Modeling (Week 3)
- **Milestone 3.1:** K-means clustering implementation complete
- **Milestone 3.2:** Cluster evaluation and analysis implemented
- **Milestone 3.3:** KNN classification implementation complete
- **Milestone 3.4:** Test dataset created and preprocessed

### Phase 4: Evaluation & Documentation (Week 4)
- **Milestone 4.1:** Evaluation metrics and comparative analysis complete
- **Milestone 4.2:** Visualization module implemented
- **Milestone 4.3:** Create the final Markdown analysis reports and the CLI script for running the pipeline.
- **Milestone 4.4:** Documentation and final deliverables packaged

### Phase 5: Testing & Refinement (Week 5)
- **Milestone 5.1:** Full test suite complete with >70% coverage
- **Milestone 5.2:** Performance optimization completed
- **Milestone 5.3:** User guide and API documentation finalized
- **Milestone 5.4:** Final review and release preparation

---

## 12. Assumptions and Dependencies

### 11.1 Assumptions
- Categories are mutually exclusive (no overlap)
- Sentences are in English
- Users have basic Python and ML knowledge
- Computational resources sufficient for small dataset

### 11.2 Dependencies
- Python environment with required libraries
- Sufficient labeled data for meaningful analysis
- Stable versions of scikit-learn and pandas

---

## 12. Appendix

### 12.1 Category Definitions

**Sports (A):**
- Topics: games, teams, players, scores, championships, tournaments
- Keywords: win, score, game, team, player, match, championship

**Politics (B):**
- Topics: elections, laws, government, policies, politicians, voting
- Keywords: election, vote, government, law, policy, president, senator

**Technology (C):**
- Topics: gadgets, AI, software, innovations, devices, programming
- Keywords: software, AI, device, computer, algorithm, technology, app

### 12.2 Example Sentences

**Sports:**
- "The basketball team won the championship game last night."
- "The soccer player scored three goals in the final match."

**Politics:**
- "The senate voted to pass the new healthcare legislation."
- "The president announced changes to immigration policy."

**Technology:**
- "The new smartphone features advanced artificial intelligence capabilities."
- "Software developers released an update with improved security features."

---

**Document Version:** 1.0  
**Last Updated:** November 4, 2025  
**Status:** Draft for Review