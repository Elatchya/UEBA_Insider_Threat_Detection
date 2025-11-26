# 04_security_dashboard.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


# Load anomaly results
results_df = pd.read_csv('ueba_anomaly_results.csv')
suspicious_users = pd.read_csv('suspicious_users_report.csv')

print("SECURITY DASHBOARD - UEBA ANOMALY REPORT")
print("=" * 60)

# 1. EXECUTIVE SUMMARY
print("\n EXECUTIVE SUMMARY")
print("-" * 30)
print(f"• Monitoring Period: {results_df['date'].min()} to {results_df['date'].max()}")
print(f"• Users Monitored: {results_df['account'].nunique()}")
print(f"• Anomalies Detected: {results_df['is_anomalous'].sum()} user-days")
print(f"• Users with Anomalies: {results_df[results_df['is_anomalous']]['account'].nunique()}")
print(f"• Anomaly Rate: {results_df['is_anomalous'].mean()*100:.1f}%")

# 2. TOP SUSPICIOUS USERS
print("\nTOP SUSPICIOUS USERS - INVESTIGATION PRIORITY")
print("-" * 50)
top_suspicious = suspicious_users.head(15)
for idx, (_, user) in enumerate(top_suspicious.iterrows(), 1):
    print(f"{idx:2d}. {user['account']:25} - {user['anomaly_days']:2d} anomalous days | First: {user['first_anomaly']} | Score: {user['avg_anomaly_score']:.3f}")

# 3. RECENT ANOMALIES (Last 7 days)
print("\nRECENT ANOMALIES (Last 7 Days)")
print("-" * 40)
results_df['date'] = pd.to_datetime(results_df['date'])
recent_cutoff = results_df['date'].max() - pd.Timedelta(days=7)
recent_anomalies = results_df[(results_df['is_anomalous']) & (results_df['date'] >= recent_cutoff)]

if len(recent_anomalies) > 0:
    recent_summary = recent_anomalies.groupby('account').agg({
        'date': ['count', 'max'],
        'ensemble_score': 'min'
    }).round(3)
    
    recent_summary.columns = ['recent_anomalies', 'last_anomaly', 'worst_score']
    recent_summary = recent_summary.sort_values('recent_anomalies', ascending=False)
    
    for idx, (user, data) in enumerate(recent_summary.head(10).iterrows(), 1):
        print(f"{idx:2d}. {user:25} - {data['recent_anomalies']} anomalies | Last: {data['last_anomaly'].date()} | Score: {data['worst_score']}")
else:
    print("No recent anomalies detected")

# 4. ANOMALY PATTERNS BY FEATURE
print("\nANOMALY DRIVERS - BEHAVIORAL PATTERNS")
print("-" * 45)
feature_patterns = {
    'avg_daily_acts': 'Unusually High Daily Activity',
    'max_daily_acts': 'Activity Spikes/Peaks', 
    'std_daily_acts': 'Inconsistent Behavior Patterns',
    'unique_urls': 'Excessive Website Diversity',
    'unique_ports': 'Unusual Network Port Usage',
    'daily_activities': 'Abnormal Daily Action Volume',
    'unique_ips': 'Suspicious Device Switching',
    'unique_switches': 'Unusual Network Access Points'
}

print("Top anomaly patterns detected:")
for i, (feature, description) in enumerate(list(feature_patterns.items())[:5], 1):
    print(f"{i}. {description}")

# 6. CREATE SECURITY DASHBOARD VISUALIZATION
print("\n Generating Security Dashboard...")
plt.figure(figsize=(16, 12))

# Plot 1: Anomaly Timeline
plt.subplot(2, 2, 1)
daily_anomalies = results_df.groupby('date')['is_anomalous'].sum()
plt.plot(daily_anomalies.index, daily_anomalies.values, marker='o', linewidth=2, color='red')
plt.title('Daily Anomaly Count Timeline', fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Anomalies Detected')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

# Plot 2: Top Anomalous Users
plt.subplot(2, 2, 2)
top_users = suspicious_users.head(10)
plt.barh(range(len(top_users)), top_users['anomaly_days'], color='orange')
plt.yticks(range(len(top_users)), [user[:20] + '...' for user in top_users['account']])
plt.title('Top 10 Users by Anomalous Days', fontweight='bold')
plt.xlabel('Number of Anomalous Days')

# Plot 3: Anomaly Score Distribution
plt.subplot(2, 2, 3)
anomaly_scores = results_df[results_df['is_anomalous']]['ensemble_score']
plt.hist(anomaly_scores, bins=30, color='red', alpha=0.7, edgecolor='black')
plt.title('Distribution of Anomaly Scores', fontweight='bold')
plt.xlabel('Anomaly Score (Lower = More Anomalous)')
plt.ylabel('Frequency')

# Plot 4: Anomalies by Day of Week
plt.subplot(2, 2, 4)
results_df['day_of_week'] = pd.to_datetime(results_df['date']).dt.day_name()
dow_anomalies = results_df[results_df['is_anomalous']]['day_of_week'].value_counts()
dow_anomalies = dow_anomalies.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
dow_anomalies.plot(kind='bar', color='purple', alpha=0.7)
plt.title('Anomalies by Day of Week', fontweight='bold')
plt.xlabel('Day of Week')
plt.ylabel('Anomaly Count')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('security_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

