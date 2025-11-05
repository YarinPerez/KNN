# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-05 18:19:22
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **9** sentences. The initial dataset looked like this:

| text                                                                                                                                                               | label      | cleaned_text                                                                                                                                              | tokens                                                                                                                                                                                                                    | processed_text                                                                                                                                            |   cluster_label |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| Data analysis provides critical insights.. Additionally, the impact is still being assessed.. It's a topic of widespread interest.. with significant implications. | Technology | data analysis provides critical insights additionally the impact is still being assessed its a topic of widespread interest with significant implications | ['data', 'analysis', 'provides', 'critical', 'insights', 'additionally', 'the', 'impact', 'is', 'still', 'being', 'assessed', 'its', 'a', 'topic', 'of', 'widespread', 'interest', 'with', 'significant', 'implications'] | data analysis provides critical insights additionally the impact is still being assessed its a topic of widespread interest with significant implications |               1 |
| after much deliberation. A new strategy was implemented for the next phase.                                                                                        | Sports     | after much deliberation a new strategy was implemented for the next phase                                                                                 | ['after', 'much', 'deliberation', 'a', 'new', 'strategy', 'was', 'implemented', 'for', 'the', 'next', 'phase']                                                                                                            | after much deliberation a new strategy was implemented for the next phase                                                                                 |               0 |
| Discussions focused on future directives.. However, the public response has been varied.                                                                           | Politics   | discussions focused on future directives however the public response has been varied                                                                      | ['discussions', 'focused', 'on', 'future', 'directives', 'however', 'the', 'public', 'response', 'has', 'been', 'varied']                                                                                                 | discussions focused on future directives however the public response has been varied                                                                      |               0 |
| There are multiple perspectives.. Performance metrics were closely monitored.                                                                                      | Sports     | there are multiple perspectives performance metrics were closely monitored                                                                                | ['there', 'are', 'multiple', 'perspectives', 'performance', 'metrics', 'were', 'closely', 'monitored']                                                                                                                    | there are multiple perspectives performance metrics were closely monitored                                                                                |               0 |
| The public response has been varied.. Connectivity solutions are expanding globally.                                                                               | Technology | the public response has been varied connectivity solutions are expanding globally                                                                         | ['the', 'public', 'response', 'has', 'been', 'varied', 'connectivity', 'solutions', 'are', 'expanding', 'globally']                                                                                                       | the public response has been varied connectivity solutions are expanding globally                                                                         |               0 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                                                                                                                                               | processed_text                                                                                                                                            |   cluster_label |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| Data analysis provides critical insights.. Additionally, the impact is still being assessed.. It's a topic of widespread interest.. with significant implications. | data analysis provides critical insights additionally the impact is still being assessed its a topic of widespread interest with significant implications |               1 |
| after much deliberation. A new strategy was implemented for the next phase.                                                                                        | after much deliberation a new strategy was implemented for the next phase                                                                                 |               0 |
| Discussions focused on future directives.. However, the public response has been varied.                                                                           | discussions focused on future directives however the public response has been varied                                                                      |               0 |
| There are multiple perspectives.. Performance metrics were closely monitored.                                                                                      | there are multiple perspectives performance metrics were closely monitored                                                                                |               0 |
| The public response has been varied.. Connectivity solutions are expanding globally.                                                                               | the public response has been varied connectivity solutions are expanding globally                                                                         |               0 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **3** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.4444**.

### Top Keywords per Cluster

- **Cluster 0**: new, response has, the public, been, has been, public response, public, response, varied, been varied
- **Cluster 1**: provides critical, data, data analysis, critical insights, critical, insights, impact, analysis provides, analysis, provides
- **Cluster 2**: was high, role this, role, separately, separately citizen, this development, this, throughout, development has, broad implications

### Cluster Visualization
The clusters were visualized using tsne for dimensionality reduction. The plot is saved as `clusters_kmeans_labels.png`.

![K-means Cluster Visualization](clusters_kmeans_labels.png)

### K-means Confusion Matrix
A confusion matrix comparing the K-means cluster assignments to the ground truth labels provides insight into cluster alignment. The plot is saved as `confusion_matrix_kmeans.png`.

![K-means Confusion Matrix](confusion_matrix_kmeans.png)

## 3. KNN Classification Analysis

A K-Nearest Neighbors (KNN) classifier was trained on the original labeled data and evaluated on a separate test set. The model used **5** neighbors with a **euclidean** distance metric.

### KNN Performance Metrics

| Metric      | Value    |
|-------------|----------|
| Accuracy    | 0.3333 |
| Precision   | 0.1667 |
| Recall      | 0.3333 |
| F1-Score    | 0.2222 |

### KNN Confusion Matrix
The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `confusion_matrix_knn.png`.

![KNN Confusion Matrix](confusion_matrix_knn.png)

## 4. Comparative Analysis

Comparing the unsupervised K-means clustering with the supervised KNN classification:

| Approach | K-means (Purity) | KNN (Accuracy) |
|----------|------------------|----------------|
| Score    | 0.4444          | 0.3333         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

