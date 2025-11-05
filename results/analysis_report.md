# Text Categorization Pipeline Analysis Report

**Date:** 2025-11-05 18:14:07
**Project Name:** text_categorization
**Version:** 1.0.0

This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

## 1. Data Overview and Preprocessing

The pipeline processed a total of **300** sentences. The initial dataset looked like this:

| text                                                                                                                               | label      | cleaned_text                                                                                                                 | tokens                                                                                                                                                                              | processed_text                                                                                                               |   cluster_label |
|:-----------------------------------------------------------------------------------------------------------------------------------|:-----------|:-----------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------|----------------:|
| The discussion is ongoing.. New systems offer enhanced capabilities.. Consequently, citizen feedback played a crucial role.        | Technology | the discussion is ongoing new systems offer enhanced capabilities consequently citizen feedback played a crucial role        | ['the', 'discussion', 'is', 'ongoing', 'new', 'systems', 'offer', 'enhanced', 'capabilities', 'consequently', 'citizen', 'feedback', 'played', 'a', 'crucial', 'role']              | the discussion is ongoing new systems offer enhanced capabilities consequently citizen feedback played a crucial role        |               2 |
| User experience is a primary concern.. despite initial setbacks. The impact is still being assessed.                               | Technology | user experience is a primary concern despite initial setbacks the impact is still being assessed                             | ['user', 'experience', 'is', 'a', 'primary', 'concern', 'despite', 'initial', 'setbacks', 'the', 'impact', 'is', 'still', 'being', 'assessed']                                      | user experience is a primary concern despite initial setbacks the impact is still being assessed                             |               2 |
| Leaders convened to address pressing matters.. The impact is still being assessed.. Separately, this could shape future trends.    | Politics   | leaders convened to address pressing matters the impact is still being assessed separately this could shape future trends    | ['leaders', 'convened', 'to', 'address', 'pressing', 'matters', 'the', 'impact', 'is', 'still', 'being', 'assessed', 'separately', 'this', 'could', 'shape', 'future', 'trends']    | leaders convened to address pressing matters the impact is still being assessed separately this could shape future trends    |               2 |
| Furthermore, the impact is still being assessed.. Further details are expected soon.. The event concluded with unexpected results. | Sports     | furthermore the impact is still being assessed further details are expected soon the event concluded with unexpected results | ['furthermore', 'the', 'impact', 'is', 'still', 'being', 'assessed', 'further', 'details', 'are', 'expected', 'soon', 'the', 'event', 'concluded', 'with', 'unexpected', 'results'] | furthermore the impact is still being assessed further details are expected soon the event concluded with unexpected results |               2 |
| Meanwhile, policy adjustments are under consideration.. Security protocols were rigorously tested.. after much deliberation.       | Technology | meanwhile policy adjustments are under consideration security protocols were rigorously tested after much deliberation       | ['meanwhile', 'policy', 'adjustments', 'are', 'under', 'consideration', 'security', 'protocols', 'were', 'rigorously', 'tested', 'after', 'much', 'deliberation']                   | meanwhile policy adjustments are under consideration security protocols were rigorously tested after much deliberation       |               2 |

After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

| text                                                                                                                               | processed_text                                                                                                               |   cluster_label |
|:-----------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------|----------------:|
| The discussion is ongoing.. New systems offer enhanced capabilities.. Consequently, citizen feedback played a crucial role.        | the discussion is ongoing new systems offer enhanced capabilities consequently citizen feedback played a crucial role        |               2 |
| User experience is a primary concern.. despite initial setbacks. The impact is still being assessed.                               | user experience is a primary concern despite initial setbacks the impact is still being assessed                             |               2 |
| Leaders convened to address pressing matters.. The impact is still being assessed.. Separately, this could shape future trends.    | leaders convened to address pressing matters the impact is still being assessed separately this could shape future trends    |               2 |
| Furthermore, the impact is still being assessed.. Further details are expected soon.. The event concluded with unexpected results. | furthermore the impact is still being assessed further details are expected soon the event concluded with unexpected results |               2 |
| Meanwhile, policy adjustments are under consideration.. Security protocols were rigorously tested.. after much deliberation.       | meanwhile policy adjustments are under consideration security protocols were rigorously tested after much deliberation       |               2 |

## 2. K-means Clustering Analysis

K-means clustering was performed with **3** clusters to identify natural groupings within the text data. The clustering achieved a purity of **0.3867**.

### Top Keywords per Cluster

- **Cluster 0**: was implemented, strategy, strategy was, the next, implemented for, phase, next, new strategy, next phase, for the
- **Cluster 1**: analysis provides, analysis, insights, provides, critical insights, data analysis, provides critical, critical, data, insights many
- **Cluster 2**: are, were, analyzing, are analyzing, the situation, experts, situation, experts are, analyzing the, impact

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
| Accuracy    | 0.8500 |
| Precision   | 0.8493 |
| Recall      | 0.8500 |
| F1-Score    | 0.8486 |

### KNN Confusion Matrix
The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `confusion_matrix_knn.png`.

![KNN Confusion Matrix](confusion_matrix_knn.png)

## 4. Comparative Analysis

Comparing the unsupervised K-means clustering with the supervised KNN classification:

| Approach | K-means (Purity) | KNN (Accuracy) |
|----------|------------------|----------------|
| Score    | 0.3867          | 0.8500         |

This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

