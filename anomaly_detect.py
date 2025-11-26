import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("UEBA ANOMALY DETECTION")

print("=" * 60)

# 1. LOAD THE FEATURE MATRIX

features_df = pd.read_csv('ueba_behavioral_features.csv')
input("\nPress Enter for data preparation for detection...")

# 2. PREPARE DATA FOR ML
print("\n" + "="*60)
print("PREPARING DATA FOR MACHINE LEARNING")
print("="*60)

# Select only numerical features (exclude account and date)
feature_columns = [col for col in features_df.columns if col not in ['account', 'date']]
print(f"Using {len(feature_columns)} behavioral features:")

# Display feature categories
feature_categories = {
    'Volume': [f for f in feature_columns if 'daily' in f or 'unique' in f],
    'Temporal': [f for f in feature_columns if 'hour' in f or 'ratio' in f or 'weekend' in f],
    'Location': [f for f in feature_columns if 'ip' in f or 'switch' in f or 'vlan' in f],
    'Consistency': [f for f in feature_columns if 'std' in f or 'avg' in f or 'max' in f or 'min' in f]
}

for category, features in feature_categories.items():
    print(f"   • {category}: {len(features)} features")

# Extract features and scale them
X = features_df[feature_columns]

# Handle infinite values and scale
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


input("\nPress Enter to train Isolation Forest model...")

# 3. TRAIN ISOLATION FOREST
print("\n" + "="*60)
print("TRAINING ISOLATION FOREST MODEL")
print("="*60)
print("Training Isolation Forest...")
iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
iso_predictions = iso_forest.fit_predict(X_scaled)
iso_scores = iso_forest.decision_function(X_scaled)

# Plot Isolation Forest results
plt.figure(figsize=(10, 6))
plt.hist(iso_scores, bins=50, alpha=0.7, color='green', edgecolor='black')
plt.axvline(np.percentile(iso_scores, 5), color='red', linestyle='--', 
           label=f'Anomaly Threshold ({np.percentile(iso_scores, 5):.2f})')
plt.xlabel('Isolation Forest Score')
plt.ylabel('Frequency')
plt.title('Isolation Forest Anomaly Scores', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('isolation_forest_scores.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Isolation Forest trained - {sum(iso_predictions == -1)} anomalies detected")

input("\nPress Enter to train Local Outlier Factor model...")

# 4. TRAIN LOCAL OUTLIER FACTOR
print("\n" + "="*60)
print("TRAINING LOCAL OUTLIER FACTOR MODEL")
print("="*60)
print(" Training Local Outlier Factor...")
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=False)
lof_predictions = lof.fit_predict(X_scaled)
lof_scores = lof.negative_outlier_factor_

# Plot LOF results
plt.figure(figsize=(10, 6))
plt.hist(lof_scores, bins=50, alpha=0.7, color='orange', edgecolor='black')
plt.axvline(np.percentile(lof_scores, 5), color='red', linestyle='--', 
           label=f'Anomaly Threshold ({np.percentile(lof_scores, 5):.2f})')
plt.xlabel('LOF Negative Outlier Factor')
plt.ylabel('Frequency')
plt.title('Local Outlier Factor Scores', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lof_scores.png', dpi=300, bbox_inches='tight')
plt.show()

print(f" Local Outlier Factor trained - {sum(lof_predictions == -1)} anomalies detected")

input("\nPress Enter to combine model results...")

# 5. COMBINE MODEL RESULTS
print("\n" + "="*60)
print("COMBINING MODEL RESULTS")
print("="*60)
features_df['iso_forest_score'] = iso_scores
features_df['iso_forest_anomaly'] = iso_predictions
features_df['lof_score'] = lof_scores
features_df['lof_anomaly'] = lof_predictions

features_df['ensemble_score'] = features_df['iso_forest_score'] + features_df['lof_score']
anomaly_threshold = features_df['ensemble_score'].quantile(0.05)
features_df['is_anomalous'] = features_df['ensemble_score'] <= anomaly_threshold

print(f" Ensemble anomalies detected: {features_df['is_anomalous'].sum()} ({features_df['is_anomalous'].mean()*100:.1f}%)")

# Plot ensemble scores
plt.figure(figsize=(10, 6))
plt.hist(features_df['ensemble_score'], bins=50, alpha=0.7, color='lightblue', edgecolor='black')
plt.axvline(anomaly_threshold, color='red', linestyle='--', 
           label=f'Anomaly Threshold ({anomaly_threshold:.2f})')
plt.xlabel('Ensemble Anomaly Score')
plt.ylabel('Frequency')
plt.title('Ensemble Anomaly Score Distribution', fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ensemble_scores.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view top anomalous users...")

# 6. ANALYZE TOP ANOMALIES
print("\n" + "="*60)
print("TOP ANOMALOUS USER-DAYS")
print("="*60)
top_anomalies = features_df.nsmallest(10, 'ensemble_score')[
    ['account', 'date', 'ensemble_score', 'iso_forest_score', 'lof_score']
]

print("TOP 10 MOST ANOMALOUS USER-DAYS:")
print(top_anomalies.to_string(index=False))

# Plot top anomalies
plt.figure(figsize=(12, 6))
users_dates = [f"{row['account'][:15]}...\n{row['date']}" for _, row in top_anomalies.iterrows()]
plt.bar(range(len(top_anomalies)), -top_anomalies['ensemble_score'], color='red', alpha=0.7)
plt.xticks(range(len(top_anomalies)), users_dates, rotation=45, ha='right')
plt.ylabel('Anomaly Score Magnitude (Negative)')
plt.title('Top 10 Most Anomalous User-Days', fontweight='bold')
plt.tight_layout()
plt.savefig('top_anomalies.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view users with most anomalous days...")

# 7. USERS WITH MOST ANOMALOUS DAYS
print("\n" + "="*60)
print("USERS WITH MOST ANOMALOUS DAYS")
print("="*60)
user_anomaly_summary = features_df.groupby('account').agg({
    'is_anomalous': 'sum',
    'ensemble_score': 'mean'
}).sort_values('is_anomalous', ascending=False)

print("TOP 10 USERS BY ANOMALOUS DAYS:")
print(user_anomaly_summary.head(10).to_string())

# Plot users with most anomalies
plt.figure(figsize=(12, 6))
top_users = user_anomaly_summary.head(10)
plt.bar(range(len(top_users)), top_users['is_anomalous'], color='orange', alpha=0.7)
plt.xticks(range(len(top_users)), [user[:20] + '...' for user in top_users.index], rotation=45, ha='right')
plt.ylabel('Number of Anomalous Days')
plt.title('Top 10 Users by Anomalous Days', fontweight='bold')
plt.tight_layout()
plt.savefig('top_anomalous_users.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to analyze feature importance...")

# 8. FEATURE IMPORTANCE ANALYSIS
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Calculate feature importance by comparing anomalies vs normal behavior
normal_data = features_df[~features_df['is_anomalous']][feature_columns]
anomaly_data = features_df[features_df['is_anomalous']][feature_columns]

feature_differences = {}
for feature in feature_columns:
    normal_mean = normal_data[feature].mean()
    anomaly_mean = anomaly_data[feature].mean()
    normal_std = normal_data[feature].std()
    if normal_std > 0:
        feature_differences[feature] = abs(anomaly_mean - normal_mean) / normal_std
    else:
        feature_differences[feature] = abs(anomaly_mean - normal_mean)

feature_importance = pd.DataFrame({
    'feature': list(feature_differences.keys()),
    'importance': list(feature_differences.values())
}).sort_values('importance', ascending=False)

print("TOP 10 FEATURES DRIVING ANOMALY DETECTION:")
print(feature_importance.head(10).to_string(index=False))

# Plot feature importance
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(10)
plt.barh(range(len(top_features)), top_features['importance'], color='purple', alpha=0.7)
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Feature Importance Score')
plt.title('Top 10 Features Driving Anomaly Detection', fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view temporal anomaly patterns...")

# 9. TEMPORAL ANOMALY PATTERNS
print("\n" + "="*60)
print("TEMPORAL ANOMALY PATTERNS")
print("="*60)

# Convert date to datetime for proper plotting
features_df['date'] = pd.to_datetime(features_df['date'])
daily_anomalies = features_df.groupby('date')['is_anomalous'].mean()

plt.figure(figsize=(12, 6))
plt.plot(daily_anomalies.index, daily_anomalies.values * 100, marker='o', linewidth=2, color='red')
plt.xlabel('Date')
plt.ylabel('Anomaly Rate (%)')
plt.title('Daily Anomaly Rate Over Time', fontweight='bold')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('temporal_anomalies.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Anomaly rate range: {daily_anomalies.min()*100:.1f}% to {daily_anomalies.max()*100:.1f}%")

input("\nPress Enter to save results and view final summary...")

# 10. SAVE RESULTS
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)
features_df.to_csv('ueba_anomaly_results.csv', index=False)

# Create a summary report for security team
anomaly_summary = features_df[features_df['is_anomalous']].groupby('account').agg({
    'date': ['count', 'min', 'max'],
    'ensemble_score': 'mean'
}).round(3)

anomaly_summary.columns = ['anomaly_days', 'first_anomaly', 'last_anomaly', 'avg_anomaly_score']
anomaly_summary = anomaly_summary.sort_values('anomaly_days', ascending=False)
anomaly_summary.to_csv('suspicious_users_report.csv')

print("'ueba_anomaly_results.csv'")
print("'suspicious_users_report.csv' for security review")

# 11. FINAL SUMMARY
print("\n" + "=" * 60)
print(" UEBA ANOMALY DETECTION COMPLETED!")
print("=" * 60)
print(f" RESULTS SUMMARY:")
print(f"   • Total user-days analyzed: {len(features_df):,}")
print(f"   • Anomalous user-days detected: {features_df['is_anomalous'].sum()} ({features_df['is_anomalous'].mean()*100:.1f}%)")
print(f"   • Unique users with anomalies: {features_df[features_df['is_anomalous']]['account'].nunique()}")
print(f"   • Date range: {features_df['date'].min().date()} to {features_df['date'].max().date()}")


print(f"\nSECURITY INSIGHTS:")
print(f"   • {user_anomaly_summary.index[0]} has {user_anomaly_summary.iloc[0]['is_anomalous']} anomalous days")
print(f"   • Top feature: {feature_importance.iloc[0]['feature']}")
print(f"   • Peak anomaly date: {daily_anomalies.idxmax().date()} ({daily_anomalies.max()*100:.1f}% rate)")