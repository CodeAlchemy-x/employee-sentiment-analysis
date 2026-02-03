"""
Employee Scoring Module

This module handles monthly sentiment scoring for employees.
"""

import pandas as pd


def calculate_monthly_scores(df):
    """
    Calculate monthly sentiment scores for each employee.
    
    Scoring Logic:
    - Positive message: +1
    - Negative message: -1
    - Neutral message: 0
    - Scores are aggregated per employee per month
    
    Args:
        df (pd.DataFrame): DataFrame with columns: employee_id, date, sentiment_score
        
    Returns:
        pd.DataFrame: DataFrame with columns: employee_id, year_month, monthly_score
    """
    # Ensure date column is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Extract year-month for grouping
    df['year_month'] = df['date'].dt.to_period('M')
    
    # Group by employee and month, sum sentiment scores
    monthly_scores = df.groupby(['employee_id', 'year_month'])['sentiment_score'].sum().reset_index()
    monthly_scores.columns = ['employee_id', 'year_month', 'monthly_score']
    
    return monthly_scores


def get_employee_score_summary(monthly_scores_df):
    """
    Get summary statistics of employee scores.
    
    Args:
        monthly_scores_df (pd.DataFrame): DataFrame from calculate_monthly_scores
        
    Returns:
        pd.DataFrame: Summary statistics per employee
    """
    summary = monthly_scores_df.groupby('employee_id').agg({
        'monthly_score': ['mean', 'sum', 'count', 'min', 'max']
    }).reset_index()
    
    summary.columns = ['employee_id', 'avg_monthly_score', 'total_score', 
                       'months_active', 'min_monthly_score', 'max_monthly_score']
    
    return summary