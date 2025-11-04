# Project Explanation: Text Categorization, Clustering, and Classification

## 1. Introduction

This project demonstrates a pipeline for text categorization, utilizing both unsupervised clustering (K-means) and supervised classification (K-Nearest Neighbors - KNN) techniques. The goal is to process a small dataset of sentences, categorize them into predefined topics (Sports, Politics, Technology), and evaluate the performance of these machine learning approaches.

## 2. Methodology

The project pipeline consists of the following key stages:

1.  **Data Collection & Preprocessing:**
    *   A dataset of short sentences was created, manually labeled into three categories: Sports, Politics, and Technology.
    *   Text preprocessing involved lowercasing, removing punctuation, and tokenization.

2.  **Vectorization:**
    *   Preprocessed sentences were converted into numerical vectors using TF-IDF (Term Frequency-Inverse Document Frequency). This technique reflects the importance of a word in a document relative to a collection of documents.

3.  **Clustering (K-means):**
    *   K-means clustering was applied to the vectorized sentences with `k=3` (corresponding to the three categories). This unsupervised method groups similar sentences together based on their vector representations.

4.  **Classification (K-Nearest Neighbors - KNN):**
    *   A KNN classifier was trained on the vectorized sentences, using the K-means cluster labels as target classes. This supervised method then predicts the category of new, unseen sentences based on the categories of their nearest neighbors in the vector space.

5.  **Evaluation & Visualization:**
    *   The performance of both clustering and classification models was evaluated using relevant metrics.
    *   Visualizations were generated to illustrate cluster formations and classification results.

## 3. Key Findings and Results

### 3.1 K-means Clustering Analysis

K-means clustering aimed to discover inherent groupings within the text data.

*   **Purity Score:** 0.4

The purity score indicates the extent to which clusters contain data points from a single class. A score of 0.4 suggests that the clusters are not perfectly aligned with the original manual categories, indicating some overlap or misgrouping. This is common in unsupervised learning where the algorithm doesn't have access to the true labels.

**Visualizations:**
*   **K-means Clusters:** `results/clusters_kmeans_labels.png`
*   **True Labels:** `results/clusters_true_labels.png`
*   **Confusion Matrix (K-means vs True Labels):** `results/confusion_matrix_kmeans.png`

These plots visually represent how well the K-means algorithm grouped the sentences compared to their actual categories. The confusion matrix provides a detailed breakdown of how many sentences from each true category were assigned to each K-means cluster.

### 3.2 K-Nearest Neighbors (KNN) Classification Analysis

KNN classification was performed to predict the categories of sentences, leveraging the structure learned from the K-means clusters.

*   **Accuracy:** 0.73
*   **Precision:** 0.85
*   **Recall:** 0.73
*   **F1-Score:** 0.68

The KNN model achieved an accuracy of 73%, indicating that it correctly predicted the category for 73% of the test sentences. The precision, recall, and F1-score provide further insights into the model's performance, particularly regarding false positives and false negatives for each class.

**Visualization:**
*   **Confusion Matrix (KNN Predictions vs True Labels):** `results/confusion_matrix_knn.png`

This confusion matrix shows the performance of the KNN classifier, detailing correct and incorrect predictions for each category.

## 4. Conclusion

This project successfully implemented a text categorization pipeline using K-means clustering and KNN classification. While K-means provided an initial unsupervised grouping with a purity of 0.4, the KNN classifier, trained on these clusters, achieved a respectable accuracy of 73%. This demonstrates the potential of combining unsupervised and supervised techniques for text analysis. Further improvements could involve experimenting with different vectorization methods (e.g., word embeddings), optimizing K-means parameters, or exploring other classification algorithms.
