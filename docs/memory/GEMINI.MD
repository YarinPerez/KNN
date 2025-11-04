# Gemini Agent Project Brief

## 1. Project Objective
The goal is to build a text categorization system to compare unsupervised (K-means) and supervised (KNN) learning. The system will process 30-50 sentences across three categories (Sports, Politics, Technology), and provide a comparative analysis of the two methods.

## 2. Core Tasks
- **Data Pipeline:** Create a pipeline for text preprocessing (cleaning, tokenization), vectorization (TF-IDF), and normalization.
- **K-means Clustering:** Implement K-means (k=3) to discover categories in an unsupervised manner.
- **KNN Classification:** Train a KNN classifier on the original data, using cluster labels from K-means as targets, to predict categories for new sentences.
- **Analysis:** Compare the performance of K-means and KNN using metrics like accuracy, purity, precision, and recall. Visualize the results.

## 3. Key Technical Specifications
- **Language:** Python 3.8+
- **Libraries:** scikit-learn, pandas, numpy, nltk/spacy, matplotlib, seaborn.
- **Architecture:** Modular Python package with a core library, Jupyter notebooks for analysis, and a CLI for automation.
- **Configuration:** All parameters will be managed via a `config.yaml` file.
- **Input:** 30-50 sentences, 10+ per category.
- **Output:** Performance metrics, visualizations (cluster plots, confusion matrices), and a final report comparing the methods.

## 4. Project Structure
The project will follow a modular structure:
```
text_categorizer/
├── data/
├── preprocessing/
├── vectorization/
├── models/
├── evaluation/
└── visualization/
notebooks/
scripts/
config/
data/
```

My role is to assist in building this project, following the defined architecture and plan. I will start with setting up the project structure and then move through the phases of data pipeline development, modeling, and evaluation.
