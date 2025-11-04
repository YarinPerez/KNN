# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-04 16:31:33
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **300** sentences. The initial dataset looked like this:

|   id | text                                                                     | label      | cleaned_text                                                           | tokens                                                                                                | processed_text                                                         |   cluster_label |
|-----:|:-------------------------------------------------------------------------|:-----------|:-----------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------|----------------:|
|    3 | Innovations in renewable energy are crucial. Sentence 4 for Technology.  | Technology | innovations in renewable energy are crucial sentence 4 for technology  | ['innovations', 'in', 'renewable', 'energy', 'are', 'crucial', 'sentence', '4', 'for', 'technology']  | innovations in renewable energy are crucial sentence 4 for technology  |               1 |
|   66 | New software updates were released. Sentence 67 for Technology.          | Technology | new software updates were released sentence 67 for technology          | ['new', 'software', 'updates', 'were', 'released', 'sentence', '67', 'for', 'technology']             | new software updates were released sentence 67 for technology          |               0 |
|   52 | Politicians debated the economy. Sentence 53 for Politics.               | Politics   | politicians debated the economy sentence 53 for politics               | ['politicians', 'debated', 'the', 'economy', 'sentence', '53', 'for', 'politics']                     | politicians debated the economy sentence 53 for politics               |               2 |
|    9 | Football season is starting soon. Sentence 10 for Sports.                | Sports     | football season is starting soon sentence 10 for sports                | ['football', 'season', 'is', 'starting', 'soon', 'sentence', '10', 'for', 'sports']                   | football season is starting soon sentence 10 for sports                |               1 |
|   33 | Innovations in renewable energy are crucial. Sentence 34 for Technology. | Technology | innovations in renewable energy are crucial sentence 34 for technology | ['innovations', 'in', 'renewable', 'energy', 'are', 'crucial', 'sentence', '34', 'for', 'technology'] | innovations in renewable energy are crucial sentence 34 for technology |               1 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                                                     | processed_text                                                         |   cluster_label |
|:-------------------------------------------------------------------------|:-----------------------------------------------------------------------|----------------:|
| Innovations in renewable energy are crucial. Sentence 4 for Technology.  | innovations in renewable energy are crucial sentence 4 for technology  |               1 |
| New software updates were released. Sentence 67 for Technology.          | new software updates were released sentence 67 for technology          |               0 |
| Politicians debated the economy. Sentence 53 for Politics.               | politicians debated the economy sentence 53 for politics               |               2 |
| Football season is starting soon. Sentence 10 for Sports.                | football season is starting soon sentence 10 for sports                |               1 |
| Innovations in renewable energy are crucial. Sentence 34 for Technology. | innovations in renewable energy are crucial sentence 34 for technology |               1 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **3** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.7333**.

### Top Keywords per Cluster

- **Cluster 0**: were released, software updates, software, released, released sentence, new software, updates, were, updates were, new
- **Cluster 1**: sports, for sports, is, in, are, technology, for technology, he scored, goal in, he
- **Cluster 2**: for politics, politics, year sentence, year, held, next year, held next, next, will, will be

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
| Accuracy    | 1.0000 |
| Precision   | 1.0000 |
| Recall      | 1.0000 |
| F1-Score    | 1.0000 |

### KNN Confusion Matrix
The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `confusion_matrix_knn.png`.

![KNN Confusion Matrix](confusion_matrix_knn.png)

## 4. Comparative Analysis

Comparing the unsupervised K-means clustering with the supervised KNN classification:

| Approach | K-means (Purity) | KNN (Accuracy) |
|----------|------------------|----------------|
| Score    | 0.7333          | 1.0000         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

