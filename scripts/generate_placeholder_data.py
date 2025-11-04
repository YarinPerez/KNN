import pandas as pd
import numpy as np
from pathlib import Path

def generate_sentences(category, num_sentences):
    base_sentences = {
        "Sports": [
            "The team won the championship.",
            "He scored a goal in the match.",
            "Basketball is a popular sport.",
            "The athlete trained hard for the Olympics.",
            "Football season is starting soon."
        ],
        "Politics": [
            "The government passed a new law.",
            "Elections will be held next year.",
            "Politicians debated the economy.",
            "The policy aims to reduce inflation.",
            "Voters registered for the upcoming election."
        ],
        "Technology": [
            "Artificial intelligence is advancing rapidly.",
            "New software updates were released.",
            "Smartphones have powerful processors.",
            "Innovations in renewable energy are crucial.",
            "Programmers are developing new apps."
        ]
    }
    sentences = []
    for i in range(num_sentences):
        sentence = f"{base_sentences[category][i % len(base_sentences[category])]} Sentence {i+1} for {category}."
        sentences.append(sentence)
    return sentences

def create_dataset(num_train_per_category=100, num_test_per_category=20):
    categories = ["Sports", "Politics", "Technology"]
    
    all_train_data = []
    all_test_data = []

    for category in categories:
        train_sentences = generate_sentences(category, num_train_per_category)
        test_sentences = generate_sentences(category, num_test_per_category)
        
        for i, s in enumerate(train_sentences):
            all_train_data.append({"id": i, "text": s, "label": category})
        for i, s in enumerate(test_sentences):
            all_test_data.append({"id": i, "text": s, "label": category})

    train_df = pd.DataFrame(all_train_data)
    test_df = pd.DataFrame(all_test_data)

    # Shuffle dataframes
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Ensure data/raw directory exists
    raw_data_path = Path("data/raw")
    raw_data_path.mkdir(parents=True, exist_ok=True)

    train_output_path = raw_data_path / "sentences.csv"
    test_output_path = raw_data_path / "test_sentences.csv"

    train_df.to_csv(train_output_path, index=False)
    test_df.to_csv(test_output_path, index=False)

    print(f"Generated training dataset with {len(train_df)} sentences at {train_output_path}")
    print(f"Generated test dataset with {len(test_df)} sentences at {test_output_path}")

if __name__ == "__main__":
    create_dataset()
