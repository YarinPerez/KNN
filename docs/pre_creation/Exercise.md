# Text Categorization, Clustering, and Classification Exercise

---

## Step 1: Dataset Creation and Preprocessing

1. **Create Dataset:**  
   Collect or write \(X\) short sentences (e.g., 30-50 sentences).  
   Each sentence should clearly pertain to one of three distinct categories:
   - A = Sports (e.g., games, teams, players, scores)  
   - B = Politics (e.g., elections, laws, government, policies)  
   - C = Technology (e.g., gadgets, AI, software, innovations)  

2. **Assign Labels:**  
   Manually assign each sentence a label (A, B, or C) based on its category.  
   Ensure sentences represent the category vocabulary well to create distinguishable patterns.

3. **Preprocessing:**  
   - Clean text by lowercasing, removing punctuation, special characters, and extra spaces.  
   - Tokenize sentences into words.  
   - Optionally, remove stopwords and apply lemmatization for normalization.

4. **Vectorization:**  
   Convert preprocessed sentences into numerical vectors using techniques such as TF-IDF or sentence embeddings.  
   The vector representations should reflect the semantic and lexical differences between the categories.

5. **Normalization:**  
   Normalize the vectors (e.g., using z-score normalization) to ensure uniform scale across features.

6. **Store Data:**  
   Maintain a structured dataset that contains:  
   - Original sentence text  
   - Assigned category label (A, B, C)  
   - Corresponding normalized vector

---

## Step 2: Clustering with K-means

1. **Apply K-means:**  
   Run K-means clustering on the vectorized sentences with \(k=3\) clusters.  
   The algorithm groups sentences into clusters labeled D, E, F (arbitrary cluster indices).

2. **Evaluate Clusters:**  
   - Compare the clusters (D, E, F) to the original categories (A, B, C).  
   - Evaluate clustering performance by measuring how well clusters correspond to original labels (e.g., accuracy or purity).  
   - Analyze which sentences cluster correctly or are misclassified.  
   - Investigate the main features or keywords that characterize each cluster.

---

## Step 3: Classification with K-Nearest Neighbors (KNN)

1. **Generate New Dataset:**  
   Create \(K\) new sentences similar to the original categories.  
   Use the K-means clustering results (clusters D, E, F) to assign cluster-based labels to these new sentences.

2. **Preprocessing and Vectorization:**  
   Preprocess and vectorize these new sentences using the same steps as in Step 1.  
   Normalize the vectors similarly.

3. **Apply KNN:**  
   Use KNN classification on the new sentences’ vectors.  
   Train KNN on the original dataset’s vectors and their K-means cluster labels (D, E, F).  
   Predict the category of new sentences.

4. **Evaluate KNN:**  
   - Measure KNN prediction accuracy on the new sentences.  
   - Analyze errors to understand limits or confirm cluster-label consistency.

---

## Notes

- Distinct topical categories (Sports, Politics, Technology) maximize meaningful vector differences, improving clustering performance.  
- Normalization is critical before clustering and classification to prevent scale bias.  
- Choice of vectorization (TF-IDF, embeddings) strongly influences cluster quality.  
- This exercise compares unsupervised clustering (K-means) vs. supervised classification (KNN) with clear category alignment.

---

