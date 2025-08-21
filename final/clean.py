import pandas as pd
import re

UNCLEAR = {"n/a", "na", "none", "unknown", "null", ""}


def clean_description(text):
    """Clean a single text description by removing HTML, URLs, emails, and special characters."""
    if not isinstance(text, str):
        return ""

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove special characters, keep only alphanumeric and spaces
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    # Convert to lowercase
    text = text.lower()
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def process_description_file(file_path):
    """Process a CSV file and clean the description column."""
    df = pd.read_csv(file_path, encoding="windows-1252")
    if "description" not in df.columns:
        raise ValueError("CSV must have a 'description' column.")

    unclear_count = 0
    too_short_count = 0
    too_short_text = []

    cleaned_rows = []
    for _, row in df.iterrows():
        cleaned = clean_description(row["description"])
        if cleaned in UNCLEAR:
            unclear_count += 1
            continue
        if len(cleaned) < 10:
            too_short_count += 1
            too_short_text.append(cleaned)
            continue
        new_row = row.copy()
        new_row["description"] = cleaned
        cleaned_rows.append(new_row)

    cleaned_df = pd.DataFrame(cleaned_rows)
    print(f"Total valid records: {len(cleaned_df)}")
    print(f"Total unclear records removed: {unclear_count}")
    print(f"Total too short records: {too_short_count}")
    return cleaned_df, too_short_text


def clean_data(df):
    """Clean a DataFrame by processing the description column."""
    if "description" not in df.columns:
        raise ValueError("DataFrame must have a 'description' column.")

    unclear_count = 0
    too_short_count = 0
    too_short_text = []

    cleaned_rows = []
    for idx, row in df.iterrows():
        cleaned = clean_description(row["description"])
        if cleaned in UNCLEAR:
            unclear_count += 1
            continue
        if len(cleaned) < 10:
            too_short_count += 1
            too_short_text.append(cleaned)
            continue
        new_row = row.copy()
        new_row["description"] = cleaned
        cleaned_rows.append(new_row)

    cleaned_df = pd.DataFrame(cleaned_rows)
    print(f"Total valid records: {len(cleaned_df)}")
    print(f"Total unclear records removed: {unclear_count}")
    print(f"Total too short records: {too_short_count}")
    return cleaned_df, too_short_text
