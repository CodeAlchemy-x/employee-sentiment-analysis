"""
Sentiment Analysis Module

This module handles sentiment labeling using TextBlob.
"""

import pandas as pd

try:
    from textblob import TextBlob  # type: ignore
except ImportError as e:
    raise ImportError(
        "TextBlob is not installed. Please install it using:\n"
        "pip install textblob\n"
        "python -m textblob.download_corpora"
    ) from e


def analyze_sentiment(text):
    """
    Analyze sentiment of a given text using TextBlob.

    Args:
        text (str): Input text to analyze

    Returns:
        tuple: (sentiment_label, sentiment_score)
            - sentiment_label: 'Positive', 'Negative', or 'Neutral'
            - sentiment_score: +1, -1, or 0
    """
    if pd.isna(text) or str(text).strip() == "":
        return "Neutral", 0

    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity

    if polarity > 0.1:
        return "Positive", 1
    elif polarity < -0.1:
        return "Negative", -1
    else:
        return "Neutral", 0


def add_sentiment_columns(df, text_column="message"):
    """
    Add sentiment_label and sentiment_score columns to a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame
        text_column (str): Column containing text data

    Returns:
        pd.DataFrame: Updated DataFrame
    """
    df = df.copy()

    sentiments = df[text_column].apply(analyze_sentiment)
    df["sentiment_label"] = sentiments.apply(lambda x: x[0])
    df["sentiment_score"] = sentiments.apply(lambda x: x[1])

    return df
