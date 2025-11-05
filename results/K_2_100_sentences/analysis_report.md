# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-05 18:21:46
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **300** sentences. The initial dataset looked like this:

| text                                                                                                                                                                      | label      | cleaned_text                                                                                                                                                       | tokens                                                                                                                                                                                                                             | processed_text                                                                                                                                                     |   cluster_label |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| despite initial setbacks. The platform underwent significant upgrades.. The discussion is ongoing.                                                                        | Technology | despite initial setbacks the platform underwent significant upgrades the discussion is ongoing                                                                     | ['despite', 'initial', 'setbacks', 'the', 'platform', 'underwent', 'significant', 'upgrades', 'the', 'discussion', 'is', 'ongoing']                                                                                                | despite initial setbacks the platform underwent significant upgrades the discussion is ongoing                                                                     |               1 |
| The discussion is ongoing.. Separately, the public response has been varied.. Development cycles are increasingly rapid.                                                  | Technology | the discussion is ongoing separately the public response has been varied development cycles are increasingly rapid                                                 | ['the', 'discussion', 'is', 'ongoing', 'separately', 'the', 'public', 'response', 'has', 'been', 'varied', 'development', 'cycles', 'are', 'increasingly', 'rapid']                                                                | the discussion is ongoing separately the public response has been varied development cycles are increasingly rapid                                                 |               1 |
| Decisions will impact various sectors.                                                                                                                                    | Politics   | decisions will impact various sectors                                                                                                                              | ['decisions', 'will', 'impact', 'various', 'sectors']                                                                                                                                                                              | decisions will impact various sectors                                                                                                                              |               1 |
| sparking considerable debate. Furthermore, there are multiple perspectives.. This could shape future trends.. Preparation involved extensive training.                    | Sports     | sparking considerable debate furthermore there are multiple perspectives this could shape future trends preparation involved extensive training                    | ['sparking', 'considerable', 'debate', 'furthermore', 'there', 'are', 'multiple', 'perspectives', 'this', 'could', 'shape', 'future', 'trends', 'preparation', 'involved', 'extensive', 'training']                                | sparking considerable debate furthermore there are multiple perspectives this could shape future trends preparation involved extensive training                    |               1 |
| highlighting key differences. Development cycles are increasingly rapid.. Further details are expected soon.. In contrast, international agreements were a central theme. | Technology | highlighting key differences development cycles are increasingly rapid further details are expected soon in contrast international agreements were a central theme | ['highlighting', 'key', 'differences', 'development', 'cycles', 'are', 'increasingly', 'rapid', 'further', 'details', 'are', 'expected', 'soon', 'in', 'contrast', 'international', 'agreements', 'were', 'a', 'central', 'theme'] | highlighting key differences development cycles are increasingly rapid further details are expected soon in contrast international agreements were a central theme |               1 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                                                                                                                                                      | processed_text                                                                                                                                                     |   cluster_label |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------:|
| despite initial setbacks. The platform underwent significant upgrades.. The discussion is ongoing.                                                                        | despite initial setbacks the platform underwent significant upgrades the discussion is ongoing                                                                     |               1 |
| The discussion is ongoing.. Separately, the public response has been varied.. Development cycles are increasingly rapid.                                                  | the discussion is ongoing separately the public response has been varied development cycles are increasingly rapid                                                 |               1 |
| Decisions will impact various sectors.                                                                                                                                    | decisions will impact various sectors                                                                                                                              |               1 |
| sparking considerable debate. Furthermore, there are multiple perspectives.. This could shape future trends.. Preparation involved extensive training.                    | sparking considerable debate furthermore there are multiple perspectives this could shape future trends preparation involved extensive training                    |               1 |
| highlighting key differences. Development cycles are increasingly rapid.. Further details are expected soon.. In contrast, international agreements were a central theme. | highlighting key differences development cycles are increasingly rapid further details are expected soon in contrast international agreements were a central theme |               1 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **3** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.4000**.

### Top Keywords per Cluster

- **Cluster 0**: analysis provides, analysis, data, critical insights, critical, data analysis, insights, provides, provides critical, insights the
- **Cluster 1**: are, its, key, differences, key differences, ongoing, discussion is, the discussion, is ongoing, could
- **Cluster 2**: impact is, is still, the impact, assessed, being, being assessed, still being, still, impact, systems offer

### Cluster Visualization
The clusters were visualized using tsne for dimensionality reduction. The plot is saved as `clusters_kmeans_labels.png`.

![K-means Cluster Visualization](clusters_kmeans_labels.png)

### K-means Confusion Matrix
A confusion matrix comparing the K-means cluster assignments to the ground truth labels provides insight into cluster alignment. The plot is saved as `confusion_matrix_kmeans.png`.

![K-means Confusion Matrix](confusion_matrix_kmeans.png)

## 3. KNN Classification Analysis

A K-Nearest Neighbors (KNN) classifier was trained on the original labeled data and evaluated on a separate test set. The model used **2** neighbors with a **euclidean** distance metric.

### KNN Performance Metrics

| Metric      | Value    |
|-------------|----------|
| Accuracy    | 0.9167 |
| Precision   | 0.9206 |
| Recall      | 0.9167 |
| F1-Score    | 0.9174 |

### KNN Confusion Matrix
The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `confusion_matrix_knn.png`.

![KNN Confusion Matrix](confusion_matrix_knn.png)

## 4. Comparative Analysis

Comparing the unsupervised K-means clustering with the supervised KNN classification:

| Approach | K-means (Purity) | KNN (Accuracy) |
|----------|------------------|----------------|
| Score    | 0.4000          | 0.9167         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

