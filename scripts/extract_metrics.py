import re
import os
import json

def extract_metrics_from_report(file_path):
    with open(file_path, 'r') as f:
        content = f.read()

    dataset_size_match = re.search(r'processed a total of \*\*(\d+)\*\* sentences', content)
    kmeans_purity_match = re.search(r'The clustering achieved a purity of \*\*([\d.]+)\*\*', content)
    knn_neighbors_match = re.search(r'The model used \*\*(\d+)\*\* neighbors', content)
    knn_accuracy_match = re.search(r'\|\s*Accuracy\s*\|\s*([\d.]+)\s*\|', content)

    dataset_size = int(dataset_size_match.group(1)) if dataset_size_match else None
    kmeans_purity = float(kmeans_purity_match.group(1)) if kmeans_purity_match else None
    knn_neighbors = int(knn_neighbors_match.group(1)) if knn_neighbors_match else None
    knn_accuracy = float(knn_accuracy_match.group(1)) if knn_accuracy_match else None

    return {
        'dataset_size': dataset_size,
        'kmeans_purity': kmeans_purity,
        'knn_neighbors': knn_neighbors,
        'knn_accuracy': knn_accuracy
    }

def main():
    base_dir = "C:\\25D\\L16\\KNN\\results"
    metrics_data = []

    # Handle the main analysis_report.md if it exists and contains relevant data
    main_report_path = os.path.join(base_dir, "analysis_report.md")
    if os.path.exists(main_report_path):
        main_metrics = extract_metrics_from_report(main_report_path)
        if all(v is not None for v in main_metrics.values()):
            metrics_data.append(main_metrics)

    # Iterate through K_X_Y_sentences directories
    k_values = [2, 3, 4, 5]
    sentence_counts = [100, 10, 3]

    for k in k_values:
        for s_count in sentence_counts:
            dir_name = f"K_{k}_{s_count}_sentences"
            report_path = os.path.join(base_dir, dir_name, "analysis_report.md")
            if os.path.exists(report_path):
                metrics = extract_metrics_from_report(report_path)
                if all(v is not None for v in metrics.values()):
                    metrics_data.append(metrics)

    # Save the extracted data to a JSON file
    output_path = os.path.join(base_dir, "extracted_metrics.json")
    with open(output_path, 'w') as f:
        json.dump(metrics_data, f, indent=4)

    print(f"Extracted metrics saved to {output_path}")

if __name__ == "__main__":
    main()
