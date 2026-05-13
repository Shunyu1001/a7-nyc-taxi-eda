# Assignment 7: NYC Taxi 2015 EDA with PySpark on AWS EMR

**Shunyu Hao** | MACS 30113 - Large-Scale Computing for the Social Sciences

## Overview
Exploratory data analysis of the NYC Yellow Taxi January 2015 dataset (~12.7 million trips) using PySpark on AWS EMR. The analysis focuses on understanding tipping behavior as preparation for a tip prediction model in Assignment 8.

## Infrastructure
- **EMR Cluster**: emr-spark-8.0.0 with Spark 4.0.2
- **Instance Types**: m5.xlarge (Primary) + r8g.xlarge (Core)
- **Data**: NYC TLC Yellow Taxi January 2015 Parquet (~168MB, 12,741,035 records)

## Visualizations

### 1. Distribution of Tip Amounts
![Tip Distribution](visualizations/viz1_tip_distribution.png)
The tip amount distribution is heavily right-skewed, with the majority of tips falling between $0 and $5. There is a large spike at $0 (no tip), likely corresponding to cash payments where tips are not recorded electronically.

### 2. Average Tip and Trip Volume by Hour of Day
![Tip by Hour](visualizations/viz2_tip_by_hour.png)
Tips are highest during early morning hours (4-6 AM) when fewer trips occur, suggesting late-night riders may tip more generously. Trip volume peaks during evening rush hours (5-7 PM) but average tips remain relatively stable throughout the day.

### 3. Tip Amount by Payment Type
![Tip by Payment](visualizations/viz3_tip_by_payment.png)
Credit card payments show significantly higher average tips compared to cash payments, which record $0 tips since cash tips are not captured electronically. This makes payment_type a critical predictor variable for any tip prediction model.

### 4. Tip Amount vs Trip Distance
![Tip vs Distance](visualizations/viz4_tip_vs_distance.png)
There is a positive correlation between trip distance and tip amount, with tips increasing roughly linearly with distance up to about 20 miles. However, there is high variance at all distances, especially for shorter trips where tips range from $0 to over $20.

### 5. Tip Percentage by Day of Week
![Tip by Day](visualizations/viz5_tip_pct_by_day.png)
Tipping patterns remain fairly consistent across days of the week, with average tip percentages hovering around 13-14%. This suggests day of week alone has limited predictive power for tip amount, though it may interact with other features.

## Key Statistics
- Total records: 12,741,035
- Credit card trips: 7,879,352 (61.8%)
- Average tip (credit card): $3.00
- Average fare: $11.90
- Average trip distance: 13.13 miles

## Files
- `nyc_taxi_eda.py` - PySpark script for data analysis
- `visualizations/` - Generated visualization plots
- `README.md` - This file
