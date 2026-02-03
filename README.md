# Employee Sentiment Analysis - Final LLM Assessment

## Project Overview

This project performs comprehensive sentiment analysis on employee message data to identify patterns, trends, and potential risks in employee engagement and satisfaction.

### Key Features
- 🎯 **Sentiment Labeling**: Automatic classification of messages as Positive, Negative, or Neutral using NLP
- 📊 **Exploratory Data Analysis**: In-depth analysis with professional visualizations
- 🏆 **Employee Scoring**: Monthly sentiment scores aggregated per employee
- 🥇 **Employee Rankings**: Top 3 positive and negative employees identified each month
- ⚠️ **Flight Risk Detection**: Identifies employees at risk based on negative sentiment patterns
- 🧠 **Predictive Modeling**: Linear regression model for sentiment forecasting

---

## Project Structure

```
employee-sentiment-analysis/
│
├── notebooks/
│   └── main_analysis.ipynb         # Main Jupyter notebook with complete analysis
│
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── sentiment.py                # Sentiment analysis module (Task 1)
│   ├── scoring.py                  # Monthly scoring module (Task 3)
│   ├── ranking.py                  # Employee ranking module (Task 4)
│   ├── flight_risk.py              # Flight risk detection module (Task 5)
│   └── modeling.py                 # Predictive modeling module (Task 6)
│
├── data/
│   ├── test.csv                    # Original dataset
│   ├── processed_data_with_sentiment.csv
│   ├── monthly_scores.csv
│   ├── top_positive_rankings.csv
│   ├── top_negative_rankings.csv
│   └── flight_risk_employees.csv
│
├── visualizations/              # Generated charts and plots
│   ├── sentiment_distribution.png
│   ├── message_length_distribution.png
│   ├── employee_message_frequency.png
│   ├── monthly_trends.png
│   ├── monthly_scores_heatmap.png
│   ├── employee_rankings.png
│   ├── flight_risk_analysis.png
│   └── regression_performance.png
│
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── REPORT.md                    # Detailed analysis report
```

---

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project
```bash
cd employee-sentiment-analysis
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- pandas, numpy (data manipulation)
- matplotlib, seaborn (visualization)
- TextBlob (sentiment analysis)
- scikit-learn (machine learning)
- jupyter (notebook interface)

### Step 3: Download TextBlob Corpora (First Time Only)
```bash
python -m textblob.download_corpora
```

---

## Usage

### Option 1: Run Jupyter Notebook (Recommended)

1. **Start Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

2. **Open the main notebook:**
   - Navigate to `notebooks/main_analysis.ipynb`
   - Run all cells sequentially (Cell → Run All)

3. **Review outputs:**
   - Interactive visualizations
   - Statistical summaries
   - Model evaluation results

### Option 2: Use Python Scripts Directly

```python
import pandas as pd
from src.sentiment import add_sentiment_columns
from src.scoring import calculate_monthly_scores
from src.ranking import rank_employees_by_month
from src.flight_risk import identify_flight_risk
from src.modeling import prepare_features, build_linear_regression_model

# Load data
df = pd.read_csv('data/test.csv')

# Add sentiment labels
df = add_sentiment_columns(df)

# Calculate monthly scores
monthly_scores = calculate_monthly_scores(df)

# Rank employees
rankings = rank_employees_by_month(monthly_scores)

# Identify flight risks
flight_risk = identify_flight_risk(df)

# Build predictive model
features = prepare_features(df)
model_results = build_linear_regression_model(features)
```

---

## Methodology

### Task 1: Sentiment Labeling
**Tool:** TextBlob NLP library

**Classification Logic:**
- Analyzes polarity score of each message (-1 to +1)
- **Positive**: polarity > 0.1 → score = +1
- **Negative**: polarity < -0.1 → score = -1
- **Neutral**: -0.1 ≤ polarity ≤ 0.1 → score = 0

### Task 2: Exploratory Data Analysis
- Dataset overview (shape, columns, data types)
- Missing value analysis
- Sentiment distribution analysis
- Message length and word count statistics
- Employee message frequency
- Monthly temporal trends
- Comprehensive visualizations

### Task 3: Monthly Employee Sentiment Scoring
**Scoring System:**
- Positive message: +1
- Negative message: -1
- Neutral message: 0

**Aggregation:**
- Scores are summed per employee per calendar month
- Scores reset at the start of each new month
- Example: Employee with 3 positive, 2 negative, 1 neutral = +1 monthly score

### Task 4: Employee Ranking
**For Each Month:**
- Top 3 employees with highest sentiment scores (most positive)
- Top 3 employees with lowest sentiment scores (most negative)

**Tie-Breaking:**
- When scores are equal, employees are sorted alphabetically by employee_id

### Task 5: Flight Risk Identification
**Definition:**
- Employee is flagged as "at risk" if they post ≥ 4 negative messages within any rolling 30-day window

**Key Features:**
- Window is independent of calendar months
- Uses rolling window analysis
- Captures sustained negative sentiment patterns

### Task 6: Predictive Modeling (Linear Regression)
**Features:**
1. `message_frequency`: Number of messages per employee per month
2. `avg_message_length`: Average character length of messages
3. `avg_word_count`: Average number of words per message

**Target Variable:**
- `monthly_sentiment_score`: Aggregated monthly sentiment

**Evaluation Metrics:**
- **R² Score**: Proportion of variance explained (0 to 1, higher is better)
- **MSE** (Mean Squared Error): Average squared prediction error
- **MAE** (Mean Absolute Error): Average absolute prediction error

**Model Interpretation:**
- Coefficients indicate feature importance and direction of influence
- Positive coefficient = feature increases sentiment
- Negative coefficient = feature decreases sentiment

---

## Key Insights & Findings

### Sentiment Distribution
- Overall sentiment breakdown across all messages
- Identifies whether team morale is generally positive, negative, or neutral

### Employee Patterns
- Identifies most active communicators
- Highlights employees with consistently positive or negative sentiment
- Reveals temporal trends in team morale

### Flight Risk Analysis
- Early warning system for employee disengagement
- Enables proactive HR intervention
- Tracks sustained negative sentiment patterns

### Predictive Insights
- Understands which communication patterns correlate with sentiment
- Forecasts future sentiment based on behavioral features
- Guides strategies for improving employee engagement

---

## Output Files

After running the analysis, the following files are generated:

### Processed Data Files (`/data`)
- `processed_data_with_sentiment.csv`: Original data with sentiment labels
- `monthly_scores.csv`: Aggregated monthly scores per employee
- `top_positive_rankings.csv`: Top 3 positive employees per month
- `top_negative_rankings.csv`: Top 3 negative employees per month
- `flight_risk_employees.csv`: Employees identified at flight risk

### Visualizations (`/visualizations`)
- `sentiment_distribution.png`: Pie and bar charts of sentiment breakdown
- `message_length_distribution.png`: Histograms of message characteristics
- `employee_message_frequency.png`: Message counts by employee
- `monthly_trends.png`: Time series analysis of sentiment
- `monthly_scores_heatmap.png`: Heatmap of employee scores over time
- `employee_rankings.png`: Line charts of top performers
- `flight_risk_analysis.png`: Bar charts and timelines of at-risk employees
- `regression_performance.png`: Model evaluation plots

---

## Dependencies

```
pandas==2.1.4          # Data manipulation
numpy==1.26.2          # Numerical computing
matplotlib==3.8.2      # Plotting
seaborn==0.13.0        # Statistical visualization
textblob==0.17.1       # NLP and sentiment analysis
scikit-learn==1.3.2    # Machine learning
jupyter==1.0.0         # Notebook interface
ipykernel==6.27.1      # Jupyter kernel
python-dateutil==2.8.2 # Date manipulation
openpyxl==3.1.2        # Excel file support
```

---

## Troubleshooting

### Issue: TextBlob corpora not found
**Solution:**
```bash
python -m textblob.download_corpora
```

### Issue: Module not found errors
**Solution:**
```bash
pip install -r requirements.txt --upgrade
```

### Issue: Jupyter kernel crashes
**Solution:**
```bash
pip install ipykernel --upgrade
python -m ipykernel install --user
```

### Issue: Plots not displaying
**Solution:**
Add this to the first cell of the notebook:
```python
%matplotlib inline
```

---

## Future Enhancements

1. **Advanced NLP Models**: Implement transformer-based models (BERT, RoBERTa) for improved sentiment accuracy
2. **Topic Modeling**: Use LDA to identify recurring themes in messages
3. **Real-time Dashboard**: Build interactive Streamlit/Dash dashboard for live monitoring
4. **Anomaly Detection**: Flag unusual sentiment patterns automatically
5. **Multi-language Support**: Extend analysis to non-English messages
6. **Deep Learning Models**: Implement LSTM/GRU for time-series sentiment forecasting
7. **Demographic Analysis**: Correlate sentiment with employee departments, roles, tenure

---

## Contact & Support

For questions, issues, or suggestions:
- Review the detailed `REPORT.md` for methodology and findings
- Check the Jupyter notebook for inline documentation
- Examine module docstrings in `/src` for API documentation

---

## License

This project is created for educational and assessment purposes.

---

## Acknowledgments

- **TextBlob**: Simple NLP library for sentiment analysis
- **scikit-learn**: Comprehensive machine learning toolkit
- **pandas**: Powerful data manipulation library
- **matplotlib & seaborn**: Beautiful visualization libraries

---

**Project Status:** ✅ Complete and Production-Ready

**Last Updated:** 2025

**Version:** 1.0.0