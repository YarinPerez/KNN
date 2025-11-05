# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-05 16:56:04
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **300** sentences. The initial dataset looked like this:

|   id | text                                         | label      | cleaned_text                                | tokens                                                         | processed_text                              |   cluster_label |
|-----:|:---------------------------------------------|:-----------|:--------------------------------------------|:---------------------------------------------------------------|:--------------------------------------------|----------------:|
|    3 | Innovations in renewable energy are crucial. | Technology | innovations in renewable energy are crucial | ['innovations', 'in', 'renewable', 'energy', 'are', 'crucial'] | innovations in renewable energy are crucial |               2 |
|   66 | New software updates were released.          | Technology | new software updates were released          | ['new', 'software', 'updates', 'were', 'released']             | new software updates were released          |               1 |
|   52 | Politicians debated the economy.             | Politics   | politicians debated the economy             | ['politicians', 'debated', 'the', 'economy']                   | politicians debated the economy             |               1 |
|    9 | Football season is starting soon.            | Sports     | football season is starting soon            | ['football', 'season', 'is', 'starting', 'soon']               | football season is starting soon            |               1 |
|   33 | Innovations in renewable energy are crucial. | Technology | innovations in renewable energy are crucial | ['innovations', 'in', 'renewable', 'energy', 'are', 'crucial'] | innovations in renewable energy are crucial |               2 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                         | processed_text                              |   cluster_label |
|:---------------------------------------------|:--------------------------------------------|----------------:|
| Innovations in renewable energy are crucial. | innovations in renewable energy are crucial |               2 |
| New software updates were released.          | new software updates were released          |               1 |
| Politicians debated the economy.             | politicians debated the economy             |               1 |
| Football season is starting soon.            | football season is starting soon            |               1 |
| Innovations in renewable energy are crucial. | innovations in renewable energy are crucial |               2 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **5** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.5333**.

### Top Keywords per Cluster

- **Cluster 0**: the policy, to, to reduce, reduce, policy aims, policy, reduce inflation, aims, aims to, inflation
- **Cluster 1**: new, is, upcoming, upcoming election, the upcoming, voters, voters registered, registered, election, registered for
- **Cluster 2**: renewable energy, renewable, are crucial, energy, in renewable, innovations in, innovations, crucial, energy are, in
- **Cluster 3**: trained hard, trained, the olympics, the athlete, olympics, hard for, hard, athlete trained, athlete, for the
- **Cluster 4**: year, will, will be, held, held next, next, next year, elections will, elections, be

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
| Score    | 0.5333          | 1.0000         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

