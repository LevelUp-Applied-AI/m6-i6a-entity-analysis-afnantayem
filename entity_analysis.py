"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy

from itertools import combinations


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame unchanged
    df = pd.read_csv(filepath)
    return df


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    # TODO: Copy df, apply unicodedata.normalize('NFC', t) to each
    #       text, branch on language for English vs. Arabic handling,
    #       write results into a new `processed_text` column
    processed_df = df.copy()

    def normalize_text(row):
        normalized = unicodedata.normalize("NFC", row["text"])

        if row["language"] == "en":
            return normalized
        elif row["language"] == "ar":
            return normalized   # or ""
        else:
            return normalized

    processed_df["processed_text"] = processed_df.apply(
        normalize_text,
        axis=1
    )

    return processed_df


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to language == 'en', process each text with nlp,
    #       collect entities into rows, return as a DataFrame

    english_df = df[df["language"] == "en"]

    entity_rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        doc = nlp(text)

        for ent in doc.ents:
            entity_rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    entity_df = pd.DataFrame(entity_rows)

    return entity_df


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    # TODO: Count entity frequencies (top 20), compute label totals,
    #       build co-occurrence pairs, and join on articles_df.id to
    #       compute per-category entity-label counts

    # Top entities
    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
    )

    # Label counts
    label_counts = entity_df["entity_label"].value_counts().to_dict()

    # Co-occurrence
    co_occurrence_counts = {}

    for text_id, group in entity_df.groupby("text_id"):
        unique_entities = group["entity_text"].unique()

        for pair in combinations(sorted(unique_entities), 2):
            co_occurrence_counts[pair] = (
                co_occurrence_counts.get(pair, 0) + 1
            )

    co_occurrence = pd.DataFrame([
        {
            "entity_a": pair[0],
            "entity_b": pair[1],
            "co_count": count
        }
        for pair, count in co_occurrence_counts.items()
    ])

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence[co_occurrence["co_count"] >= 2]
            .sort_values("co_count", ascending=False)
            .head(50)
        )

    # Per-category stats
    merged = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left"
    )

    per_category = (
        merged
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
    )

    return {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category
    }


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    # TODO: Create a horizontal bar chart of top entities, colored or
    #       grouped by entity type, save to output_path
    top_entities = stats["top_entities"]

    if top_entities is None or top_entities.empty:
        print("No data to visualize.")
        return

    # Sort for better visualization
    top_entities = top_entities.sort_values("count", ascending=True)

    # Color mapping for entity labels
    label_colors = {
        "ORG": "blue",
        "GPE": "green",
        "PERSON": "orange",
        "DATE": "red",
        "EVENT": "purple"
    }

    colors = top_entities["entity_label"].map(label_colors).fillna("gray")

    # Plot
    plt.figure(figsize=(10, 8))
    plt.barh(
        top_entities["entity_text"],
        top_entities["count"],
        color=colors
    )

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Most Frequent Entities")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color, label=label)
        for label, color in label_colors.items()
    ]
    plt.legend(handles=legend_elements, title="Entity Type")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    # TODO: Build a formatted report string from the statistics
    if stats is None:
        return "No statistics available."

    label_counts = stats.get("label_counts", {})
    top_entities = stats.get("top_entities", pd.DataFrame())

    report = []

    # --- Entity counts ---
    report.append("Entity Counts by Type:")
    for label, count in label_counts.items():
        report.append(f"  - {label}: {count}")

    # --- Top 5 entities ---
    report.append("\nTop 5 Most Frequent Entities:")
    if not top_entities.empty:
        for _, row in top_entities.head(5).iterrows():
            report.append(
                f"  - {row['entity_text']} ({row['entity_label']}): {row['count']}"
            )

    # --- Top 3 co-occurring pairs ---
    report.append("\nTop 3 Co-occurring Entity Pairs:")
    if co_occurrence is not None and not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            report.append(
                f"  - {row['entity_a']} ↔ {row['entity_b']}: {row['co_count']}"
            )

    # --- Summary paragraph ---
    report.append("\nSummary:")
    report.append(
        "The analysis shows that DATE entities dominate the corpus, indicating "
        "a strong focus on timelines, deadlines, and reporting cycles in climate discourse. "
        "Frequent mentions of years such as 2030 and 2023 suggest emphasis on long-term "
        "climate goals and annual progress tracking. Geopolitical entities like Jordan "
        "highlight regional focus within the dataset. Co-occurrence patterns reveal that "
        "temporal references are closely linked with specific locations, suggesting that "
        "climate discussions often tie national contexts to time-based targets and policies."
    )

    return "\n".join(report)


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
