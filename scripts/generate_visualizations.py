import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_metrics_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return pd.DataFrame(data)

def plot_performance_trend_lines(df, output_dir):
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x='dataset_size', y='kmeans_purity', marker='o', label='K-means Purity', errorbar=None)
    sns.lineplot(data=df, x='dataset_size', y='knn_accuracy', hue='knn_neighbors', marker='o', errorbar=None)
    plt.title('Performance Trend Lines: K-means Purity vs. KNN Accuracy by Dataset Size')
    plt.xlabel('Dataset Size (Number of Sentences)')
    plt.ylabel('Score')
    plt.xticks(sorted(df['dataset_size'].unique()))
    plt.grid(True)
    plt.legend(title='Metric / KNN Neighbors')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_trend_lines.png'))
    plt.close()

def plot_heatmap_performance(df, output_dir):
    # Prepare data for heatmap
    pivot_purity = df.pivot_table(index='dataset_size', values='kmeans_purity', aggfunc='mean')
    pivot_accuracy = df.pivot_table(index='dataset_size', columns='knn_neighbors', values='knn_accuracy')

    plt.figure(figsize=(14, 7))

    plt.subplot(1, 2, 1)
    sns.heatmap(pivot_purity, annot=True, cmap='viridis', fmt=".4f", cbar_kws={'label': 'K-means Purity'})
    plt.title('K-means Purity by Dataset Size')
    plt.xlabel('K-means (Fixed K=3)')
    plt.ylabel('Dataset Size')

    plt.subplot(1, 2, 2)
    sns.heatmap(pivot_accuracy, annot=True, cmap='magma', fmt=".4f", cbar_kws={'label': 'KNN Accuracy'})
    plt.title('KNN Accuracy by Dataset Size and Neighbors (K)')
    plt.xlabel('KNN Neighbors (K)')
    plt.ylabel('Dataset Size')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'heatmap_performance.png'))
    plt.close()

def plot_side_by_side_bar_charts(df, output_dir):
    # Aggregate data for bar charts
    df_agg = df.groupby('dataset_size').agg(
        avg_kmeans_purity=('kmeans_purity', 'mean'),
        avg_knn_accuracy=('knn_accuracy', 'mean') # This will average across different knn_neighbors
    ).reset_index()

    df_melted = df_agg.melt('dataset_size', var_name='Metric', value_name='Score')
    df_melted['Metric'] = df_melted['Metric'].replace({
        'avg_kmeans_purity': 'K-means Purity',
        'avg_knn_accuracy': 'KNN Accuracy (Avg. K)'
    })

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_melted, x='dataset_size', y='Score', hue='Metric', palette='deep')
    plt.title('Comparative Performance: K-means Purity vs. KNN Accuracy by Dataset Size')
    plt.xlabel('Dataset Size (Number of Sentences)')
    plt.ylabel('Score')
    plt.grid(axis='y')
    plt.legend(title='Metric')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'side_by_side_bar_charts.png'))
    plt.close()


def main():
    metrics_file = "C:\\25D\\L16\\KNN\\results\\extracted_metrics.json"
    output_dir = "C:\\25D\\L16\\KNN\\results"

    df = load_metrics_data(metrics_file)

    # Ensure dataset_size is treated as a categorical or sorted for plotting
    df['dataset_size'] = df['dataset_size'].astype(int) # Ensure numerical sorting
    df = df.sort_values(by=['dataset_size', 'knn_neighbors'])

    plot_performance_trend_lines(df, output_dir)
    plot_heatmap_performance(df, output_dir)
    plot_side_by_side_bar_charts(df, output_dir)

    print(f"Visualizations generated and saved to {output_dir}")

if __name__ == "__main__":
    main()
