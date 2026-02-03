"""
Employee Ranking Module

Handles employee ranking based on monthly sentiment scores.
Returns top positive and negative employees per month.
"""

import pandas as pd


# --------------------------------------------------
# Ranking Function
# --------------------------------------------------

def rank_employees_by_month(monthly_scores_df, top_n=3):
    """
    Rank employees by sentiment score for each month.

    Args:
        monthly_scores_df (pd.DataFrame)
        Required columns:
            - employee_id
            - year_month
            - monthly_score

        top_n (int): Number of employees to rank per category.

    Returns:
        dict:
            {
                'top_positive': DataFrame,
                'top_negative': DataFrame
            }
    """

    required_cols = ['employee_id', 'year_month', 'monthly_score']
    missing = [c for c in required_cols if c not in monthly_scores_df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if monthly_scores_df.empty:
        raise ValueError("monthly_scores_df is empty.")

    df = monthly_scores_df.copy()

    # Ensure proper sorting of periods
    df['year_month'] = df['year_month'].astype(str)

    top_positive_list = []
    top_negative_list = []

    unique_months = sorted(df['year_month'].unique())

    for month in unique_months:

        month_data = df[df['year_month'] == month].copy()

        if month_data.empty:
            continue

        # ---------- TOP POSITIVE ----------
        pos = (
            month_data
            .sort_values(
                by=['monthly_score', 'employee_id'],
                ascending=[False, True]
            )
            .head(top_n)
            .copy()
        )

        pos['rank'] = range(1, len(pos) + 1)
        pos['rank_type'] = 'Positive'

        # ---------- TOP NEGATIVE ----------
        neg = (
            month_data
            .sort_values(
                by=['monthly_score', 'employee_id'],
                ascending=[True, True]
            )
            .head(top_n)
            .copy()
        )

        neg['rank'] = range(1, len(neg) + 1)
        neg['rank_type'] = 'Negative'

        top_positive_list.append(pos)
        top_negative_list.append(neg)

    rankings = {
        'top_positive': pd.concat(top_positive_list, ignore_index=True),
        'top_negative': pd.concat(top_negative_list, ignore_index=True)
    }

    return rankings


# --------------------------------------------------
# Display Function
# --------------------------------------------------

def display_monthly_rankings(rankings):
    """
    Return formatted ranking output.
    """

    if not rankings:
        return "No rankings available."

    output = []

    months = sorted(rankings['top_positive']['year_month'].unique())

    for month in months:

        output.append(f"\n{'='*50}")
        output.append(f"Month: {month}")
        output.append(f"{'='*50}")

        # ---------- Positive ----------
        output.append("\n🌟 TOP POSITIVE EMPLOYEES:")

        pos_data = rankings['top_positive'][
            rankings['top_positive']['year_month'] == month
        ]

        for _, row in pos_data.iterrows():
            output.append(
                f"  #{row['rank']}_toggle: {row['employee_id']} "
                f"(Score: {row['monthly_score']})"
            )

        # ---------- Negative ----------
        output.append("\n⚠️ TOP NEGATIVE EMPLOYEES:")

        neg_data = rankings['top_negative'][
            rankings['top_negative']['year_month'] == month
        ]

        for _, row in neg_data.iterrows():
            output.append(
                f"  #{row['rank']}: {row['employee_id']} "
                f"(Score: {row['monthly_score']})"
            )

    return "\n".join(output)
