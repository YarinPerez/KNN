# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-05 18:20:16
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **30** sentences. The initial dataset looked like this:

| text                                                                                                                                                   | label      | cleaned_text                                                                                                                                   | tokens                                                                                                                                                                                                   | processed_text                                                                                                                                 |   cluster_label |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------|:-----------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| Security protocols were rigorously tested.. in an unexpected turn of events.                                                                           | Technology | security protocols were rigorously tested in an unexpected turn of events                                                                      | ['security', 'protocols', 'were', 'rigorously', 'tested', 'in', 'an', 'unexpected', 'turn', 'of', 'events']                                                                                              | security protocols were rigorously tested in an unexpected turn of events                                                                      |               0 |
| Ultimately, there are multiple perspectives.. Legislative processes are often complex.                                                                 | Politics   | ultimately there are multiple perspectives legislative processes are often complex                                                             | ['ultimately', 'there', 'are', 'multiple', 'perspectives', 'legislative', 'processes', 'are', 'often', 'complex']                                                                                        | ultimately there are multiple perspectives legislative processes are often complex                                                             |               0 |
| highlighting key differences. Connectivity solutions are expanding globally.                                                                           | Technology | highlighting key differences connectivity solutions are expanding globally                                                                     | ['highlighting', 'key', 'differences', 'connectivity', 'solutions', 'are', 'expanding', 'globally']                                                                                                      | highlighting key differences connectivity solutions are expanding globally                                                                     |               0 |
| Therefore, the platform underwent significant upgrades.. Policy adjustments are under consideration.. Many factors contribute to the outcome.          | Politics   | therefore the platform underwent significant upgrades policy adjustments are under consideration many factors contribute to the outcome        | ['therefore', 'the', 'platform', 'underwent', 'significant', 'upgrades', 'policy', 'adjustments', 'are', 'under', 'consideration', 'many', 'factors', 'contribute', 'to', 'the', 'outcome']              | therefore the platform underwent significant upgrades policy adjustments are under consideration many factors contribute to the outcome        |               0 |
| This could shape future trends.. Preparation involved extensive training.. Separately, the public response has been varied.. despite initial setbacks. | Sports     | this could shape future trends preparation involved extensive training separately the public response has been varied despite initial setbacks | ['this', 'could', 'shape', 'future', 'trends', 'preparation', 'involved', 'extensive', 'training', 'separately', 'the', 'public', 'response', 'has', 'been', 'varied', 'despite', 'initial', 'setbacks'] | this could shape future trends preparation involved extensive training separately the public response has been varied despite initial setbacks |               0 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                                                                                                                                   | processed_text                                                                                                                                 |   cluster_label |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| Security protocols were rigorously tested.. in an unexpected turn of events.                                                                           | security protocols were rigorously tested in an unexpected turn of events                                                                      |               0 |
| Ultimately, there are multiple perspectives.. Legislative processes are often complex.                                                                 | ultimately there are multiple perspectives legislative processes are often complex                                                             |               0 |
| highlighting key differences. Connectivity solutions are expanding globally.                                                                           | highlighting key differences connectivity solutions are expanding globally                                                                     |               0 |
| Therefore, the platform underwent significant upgrades.. Policy adjustments are under consideration.. Many factors contribute to the outcome.          | therefore the platform underwent significant upgrades policy adjustments are under consideration many factors contribute to the outcome        |               0 |
| This could shape future trends.. Preparation involved extensive training.. Separately, the public response has been varied.. despite initial setbacks. | this could shape future trends preparation involved extensive training separately the public response has been varied despite initial setbacks |               0 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **3** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.4333**.

### Top Keywords per Cluster

- **Cluster 0**: are, future, shape, could, could shape, shape future, trends, this could, future trends, unexpected
- **Cluster 1**: dedication, remarkable, participants showed, participants, remarkable dedication, showed remarkable, showed, sectors, various sectors, decisions
- **Cluster 2**: assessed, agreements, assessed international, being assessed, being, central, central theme, debate the, theme, still

### Cluster Visualization
The clusters were visualized using tsne for dimensionality reduction. The plot is saved as `clusters_kmeans_labels.png`.

![K-means Cluster Visualization](clusters_kmeans_labels.png)

### K-means Confusion Matrix
A confusion matrix comparing the K-means cluster assignments to the ground truth labels provides insight into cluster alignment. The plot is saved as `confusion_matrix_kmeans.png`.

![K-means Confusion Matrix](confusion_matrix_kmeans.png)

## 3. KNN Classification Analysis

A K-Nearest Neighbors (KNN) classifier was trained on the original labeled data and evaluated on a separate test set. The model used **3** neighbors with a **euclidean** distance metric.

### KNN Performance Metrics

| Metric      | Value    |
|-------------|----------|
| Accuracy    | 0.5000 |
| Precision   | 0.6111 |
| Recall      | 0.5000 |
| F1-Score    | 0.5222 |

### KNN Confusion Matrix
The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `confusion_matrix_knn.png`.

![KNN Confusion Matrix](confusion_matrix_knn.png)

## 4. Comparative Analysis

Comparing the unsupervised K-means clustering with the supervised KNN classification:

| Approach | K-means (Purity) | KNN (Accuracy) |
|----------|------------------|----------------|
| Score    | 0.4333          | 0.5000         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

