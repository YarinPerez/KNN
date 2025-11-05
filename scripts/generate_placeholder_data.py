import argparse
from pathlib import Path

import pandas as pd


def create_dataset(num_train_per_category=100, num_test_per_category=20):
    categories = ["Sports", "Politics", "Technology"]

    base_phrases_map = {
        "Sports": [
            "The event concluded with unexpected results.",
            "Participants showed remarkable dedication.",
            "The rules of engagement were clearly defined.",
            "Performance metrics were closely monitored.",
            "A new strategy was implemented for the next phase.",
            "The physical demands were considerable.",
            "Audience engagement was high throughout.",
            "Competitive spirit was evident among all.",
            "Preparation involved extensive training.",
            "The outcome generated much discussion.",
        ],
        "Politics": [
            "Discussions focused on future directives.",
            "Public discourse highlighted key differences.",
            "Decisions will impact various sectors.",
            "Leaders convened to address pressing matters.",
            "The framework for cooperation was established.",
            "Citizen feedback played a crucial role.",
            "Legislative processes are often complex.",
            "International agreements were a central theme.",
            "The administration outlined its priorities.",
            "Policy adjustments are under consideration.",
        ],
        "Technology": [
            "New systems offer enhanced capabilities.",
            "Innovation drives market evolution.",
            "Data analysis provides critical insights.",
            "Security protocols were rigorously tested.",
            "The platform underwent significant upgrades.",
            "User experience is a primary concern.",
            "Development cycles are increasingly rapid.",
            "Algorithms are continuously refined.",
            "Connectivity solutions are expanding globally.",
            "Digital transformation is a key objective.",
        ],
    }

    common_phrases = [
        "This development has broad implications.",
        "Experts are analyzing the situation.",
        "The public response has been varied.",
        "Further details are expected soon.",
        "It's a topic of widespread interest.",
        "Many factors contribute to the outcome.",
        "The discussion is ongoing.",
        "There are multiple perspectives.",
        "This could shape future trends.",
        "The impact is still being assessed.",
    ]

    connectors = [
        " Additionally,",
        " Moreover,",
        " In contrast,",
        " However,",
        " Therefore,",
        " Consequently,",
        " Furthermore,",
        " Meanwhile,",
        " Separately,",
        " Ultimately,",
    ]

    modifiers = [
        " with significant implications",
        " after much deliberation",
        " despite initial setbacks",
        " leading to new challenges",
        " sparking considerable debate",
        " drawing international attention",
        " requiring careful consideration",
        " in an unexpected turn of events",
        " highlighting key differences",
        " underscoring the need for action",
    ]

    all_sentences = []
    import random

    for category in categories:
        base_phrases = base_phrases_map[category]
        num_total_needed = num_train_per_category + num_test_per_category
        for i in range(num_total_needed):
            # Select a category-specific phrase
            category_phrase = random.choice(base_phrases)
            sentence_parts = [category_phrase]

            # Randomly decide whether to add a common phrase (higher chance)
            if random.random() < 0.8:
                common_phrase = random.choice(common_phrases)
                sentence_parts.append(common_phrase)

            # Randomly decide whether to add a connector and another phrase
            if random.random() < 0.4:  # 40% chance to add a connector and another phrase
                connector = random.choice(connectors)
                # Could be another common phrase or a phrase from a different category
                if random.random() < 0.6:  # 60% chance for another common phrase
                    additional_phrase = random.choice(common_phrases)
                else:  # 40% chance for a phrase from a different category
                    other_categories = [c for c in categories if c != category]
                    if other_categories:
                        random_other_category = random.choice(other_categories)
                        additional_phrase = random.choice(base_phrases_map[random_other_category])
                    else:
                        additional_phrase = random.choice(common_phrases) # Fallback if only one category
                sentence_parts.append(f"{connector.strip()} {additional_phrase.lower()[0]}{additional_phrase[1:]}") # Lowercase start of additional phrase

            # Randomly decide whether to add a modifier
            if random.random() < 0.5: # 50% chance to add a modifier
                modifier = random.choice(modifiers)
                sentence_parts.append(modifier)

            # Shuffle parts to create more varied sentence structures
            random.shuffle(sentence_parts)
            sentence_text = ". ".join([s.strip() for s in sentence_parts if s.strip()])
            sentence_text = sentence_text.replace(" .", ".").strip()
            if not sentence_text.endswith('.'):
                sentence_text += '.'

            all_sentences.append({"id": i, "text": sentence_text, "label": category})

    df = pd.DataFrame(all_sentences)

    # Note: id column is not used for analysis or model training but kept for potential debugging/tracking if needed.
    # It is dropped before model training in run_pipeline.py.

    # Split into training and testing sets ensuring no overlap in content within each category
    # The 'id' column is maintained here but will be dropped later in the pipeline
    # This shuffle ensures that training and testing sets are randomly distributed for each category.


    # Split into training and testing sets ensuring no overlap in content
    train_df_list = []
    test_df_list = []

    for category in categories:
        category_df = df[df["label"] == category].sample(frac=1, random_state=42).reset_index(drop=True)

        # Ensure no overlap by taking distinct slices
        train_df_list.append(category_df.iloc[:num_train_per_category])
        test_df_list.append(category_df.iloc[num_train_per_category : num_train_per_category + num_test_per_category])

    train_df = pd.concat(train_df_list).sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = pd.concat(test_df_list).sample(frac=1, random_state=42).reset_index(drop=True)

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
    parser = argparse.ArgumentParser(description="Generate placeholder text categorization data.")
    parser.add_argument(
        "--num_train_per_category",
        type=int,
        default=10,
        help="Number of training sentences to generate per category.",
    )
    parser.add_argument(
        "--num_test_per_category",
        type=int,
        default=1,
        help="Number of test sentences to generate per category.",
    )
    args = parser.parse_args()
    create_dataset(num_train_per_category=args.num_train_per_category, num_test_per_category=args.num_test_per_category)
