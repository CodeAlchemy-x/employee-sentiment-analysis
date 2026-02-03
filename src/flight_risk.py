"""
Flight Risk Detection Module

This module identifies employees at risk of leaving based on negative sentiment patterns.
"""

import pandas as pd
from datetime import timedelta


def identify_flight_risk(df, negative_threshold=4, window_days=30):
    """
    Identify employees at flight risk based on negative message frequency.
    
    Flight Risk Definition:
    - 4 or more negative messages within any rolling 30-day window
    - Window is independent of calendar months
    
    Args:
        df (pd.DataFrame): DataFrame with employee_id, date, sentiment_label
        negative_threshold (int): Number of negative messages to trigger risk flag
        window_days (int): Size of rolling window in days
        
    Returns:
        pd.DataFrame: Employees at risk with details of risk periods
    """
    # Ensure date is datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Filter only negative messages
    negative_df = df[df['sentiment_label'] == 'Negative'].copy()
    
    # Sort by employee and date
    negative_df = negative_df.sort_values(['employee_id', 'date'])
    
    flight_risk_records = []
    
    # Process each employee
    for employee_id in negative_df['employee_id'].unique():
        emp_data = negative_df[negative_df['employee_id'] == employee_id].copy()
        
        # For each negative message, check if there are 4+ negatives in 30 days
        for idx, row in emp_data.iterrows():
            current_date = row['date']
            window_start = current_date - timedelta(days=window_days)
            
            # Count negative messages in the window
            messages_in_window = emp_data[
                (emp_data['date'] >= window_start) & 
                (emp_data['date'] <= current_date)
            ]
            
            neg_count = len(messages_in_window)
            
            # If threshold exceeded, record this risk period
            if neg_count >= negative_threshold:
                flight_risk_records.append({
                    'employee_id': employee_id,
                    'risk_detected_date': current_date,
                    'window_start': window_start,
                    'window_end': current_date,
                    'negative_message_count': neg_count
                })
    
    if len(flight_risk_records) == 0:
        return pd.DataFrame(columns=['employee_id', 'risk_detected_date', 'window_start', 
                                     'window_end', 'negative_message_count'])
    
    flight_risk_df = pd.DataFrame(flight_risk_records)
    
    # Remove duplicate risk periods for same employee (keep first detection)
    flight_risk_df = flight_risk_df.drop_duplicates(subset=['employee_id'], keep='first')
    
    return flight_risk_df


def get_flight_risk_summary(flight_risk_df):
    """
    Generate summary of flight risk analysis.
    
    Args:
        flight_risk_df (pd.DataFrame): Output from identify_flight_risk
        
    Returns:
        dict: Summary statistics
    """
    if len(flight_risk_df) == 0:
        return {
            'total_at_risk': 0,
            'risk_employees': [],
            'avg_negative_count': 0
        }
    
    summary = {
        'total_at_risk': len(flight_risk_df),
        'risk_employees': sorted(flight_risk_df['employee_id'].tolist()),
        'avg_negative_count': flight_risk_df['negative_message_count'].mean()
    }
    
    return summary