import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from functools import reduce

# LOAD THE DATASET
print("="*60)
print("LOADING DATASET")

print("="*60)
df = pd.read_csv('UEBA_dataset.csv')

# Convert time column to datetime
df['time'] = pd.to_datetime(df['time'], format='%d-%m-%Y %H:%M')
df['date'] = df['time'].dt.date
df['hour'] = df['time'].dt.hour
df['day_of_week'] = df['time'].dt.day_name()

print(f"Time range: {df['time'].min()} to {df['time'].max()}")

input("\nPress Enter to create Volume Features...")

# A. VOLUME FEATURES (How much?)
print("\n" + "="*60)
print("A. VOLUME FEATURES - How much activity?")
print("="*60)
volume_features = df.groupby(['account', 'date']).agg({
    'id': 'count',           # Total activities per day
    'url': 'nunique',        # Unique URLs accessed per day
    'IP': 'nunique',         # Unique IPs used per day  
    'switchIP': 'nunique',   # Unique switches accessed per day
    'port': 'nunique'        # Unique ports used per day
}).reset_index()

volume_features.columns = ['account', 'date', 'daily_activities', 'unique_urls', 
                          'unique_ips', 'unique_switches', 'unique_ports']
print(f"Volume features created: {volume_features.shape}")

# Plot Volume Features
print("\n PLOTTING VOLUME FEATURES")
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.hist(volume_features['daily_activities'], bins=30, color='skyblue', alpha=0.7, edgecolor='black')
plt.title('Daily Activities Distribution', fontweight='bold')
plt.xlabel('Activities per Day')
plt.ylabel('Frequency')

plt.subplot(2, 2, 2)
plt.hist(volume_features['unique_urls'], bins=30, color='lightgreen', alpha=0.7, edgecolor='black')
plt.title('Unique URLs per Day', fontweight='bold')
plt.xlabel('Unique URLs')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.hist(volume_features['unique_ips'], bins=30, color='orange', alpha=0.7, edgecolor='black')
plt.title('Unique IPs per Day', fontweight='bold')
plt.xlabel('Unique IPs')
plt.ylabel('Frequency')

plt.subplot(2, 2, 4)
plt.hist(volume_features['unique_ports'], bins=30, color='purple', alpha=0.7, edgecolor='black')
plt.title('Unique Ports per Day', fontweight='bold')
plt.xlabel('Unique Ports')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('volume_features_plot.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to create Temporal Features...")

# B. TEMPORAL FEATURES (When?)
print("\n" + "="*60)
print("B. TEMPORAL FEATURES - When do they work?")
print("="*60)
df['is_weekend'] = df['time'].dt.dayofweek >= 5
df['is_work_hours'] = (df['hour'] >= 8) & (df['hour'] <= 17)
df['is_after_hours'] = ~df['is_work_hours']

temporal_features = df.groupby('account').agg({
    'hour': ['mean', 'std', 'min', 'max'],  # Activity timing patterns
    'is_weekend': 'mean',                   # Weekend activity ratio
    'is_work_hours': 'mean',                # Work hours ratio
    'is_after_hours': 'mean'                # After hours ratio
}).reset_index()

temporal_features.columns = ['account', 'avg_activity_hour', 'hour_std', 
                            'earliest_activity', 'latest_activity', 
                            'weekend_ratio', 'work_hours_ratio', 'after_hours_ratio']
print(f"Temporal features created: {temporal_features.shape}")

# Plot Temporal Features
print("\nPLOTTING TEMPORAL FEATURES")
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.hist(temporal_features['avg_activity_hour'], bins=24, color='red', alpha=0.7, edgecolor='black')
plt.title('Average Activity Hour', fontweight='bold')
plt.xlabel('Hour of Day')
plt.ylabel('Frequency')
plt.xticks(range(0, 24, 2))

plt.subplot(2, 2, 2)
plt.hist(temporal_features['hour_std'], bins=30, color='blue', alpha=0.7, edgecolor='black')
plt.title('Hour Consistency (Std Dev)', fontweight='bold')
plt.xlabel('Standard Deviation of Hours')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.hist(temporal_features['weekend_ratio'], bins=30, color='green', alpha=0.7, edgecolor='black')
plt.title('Weekend Activity Ratio', fontweight='bold')
plt.xlabel('Ratio of Weekend Activities')
plt.ylabel('Frequency')

plt.subplot(2, 2, 4)
plt.hist(temporal_features['after_hours_ratio'], bins=30, color='orange', alpha=0.7, edgecolor='black')
plt.title('After Hours Activity Ratio', fontweight='bold')
plt.xlabel('Ratio of After Hours Activities')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('temporal_features_plot.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to create Location Features...")

# C. LOCATION FEATURES (Where from?)
print("\n" + "="*60)
print("C. LOCATION FEATURES - Where from?")
print("="*60)
location_features = df.groupby('account').agg({
    'IP': 'nunique',           # Total unique IPs used
    'switchIP': 'nunique',     # Total unique switches
    'vlan': 'nunique',         # VLAN diversity
}).reset_index()

location_features.columns = ['account', 'total_unique_ips', 'total_unique_switches', 'vlan_diversity']
print(f"Location features created: {location_features.shape}")

# Plot Location Features
print("\n PLOTTING LOCATION FEATURES")
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.hist(location_features['total_unique_ips'], bins=30, color='brown', alpha=0.7, edgecolor='black')
plt.title('Total Unique IPs Used', fontweight='bold')
plt.xlabel('Number of Unique IPs')
plt.ylabel('Frequency')

plt.subplot(2, 2, 2)
plt.hist(location_features['total_unique_switches'], bins=30, color='teal', alpha=0.7, edgecolor='black')
plt.title('Total Unique Switches', fontweight='bold')
plt.xlabel('Number of Unique Switches')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.hist(location_features['vlan_diversity'], bins=30, color='purple', alpha=0.7, edgecolor='black')
plt.title('VLAN Diversity', fontweight='bold')
plt.xlabel('Number of Unique VLANs')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('location_features_plot.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to create Consistency Features...")

# D. BEHAVIORAL CONSISTENCY FEATURES (How consistent?)
print("\n" + "="*60)
print("D. CONSISTENCY FEATURES - How consistent?")
print("="*60)
user_daily_activity = df.groupby(['account', 'date']).size().reset_index(name='daily_count')
consistency_features = user_daily_activity.groupby('account').agg({
    'daily_count': ['mean', 'std', 'max', 'min']  # Activity pattern consistency
}).reset_index()

consistency_features.columns = ['account', 'avg_daily_acts', 'std_daily_acts', 
                               'max_daily_acts', 'min_daily_acts']
print(f"Consistency features created: {consistency_features.shape}")

# Plot Consistency Features
print("\nPLOTTING CONSISTENCY FEATURES")
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.hist(consistency_features['avg_daily_acts'], bins=30, color='navy', alpha=0.7, edgecolor='black')
plt.title('Average Daily Activities', fontweight='bold')
plt.xlabel('Average Activities per Day')
plt.ylabel('Frequency')

plt.subplot(2, 2, 2)
plt.hist(consistency_features['std_daily_acts'], bins=30, color='maroon', alpha=0.7, edgecolor='black')
plt.title('Daily Activity Consistency (Std Dev)', fontweight='bold')
plt.xlabel('Standard Deviation of Daily Activities')
plt.ylabel('Frequency')

plt.subplot(2, 2, 3)
plt.hist(consistency_features['max_daily_acts'], bins=30, color='darkgreen', alpha=0.7, edgecolor='black')
plt.title('Maximum Daily Activities', fontweight='bold')
plt.xlabel('Maximum Activities in a Day')
plt.ylabel('Frequency')

plt.subplot(2, 2, 4)
plt.hist(consistency_features['min_daily_acts'], bins=30, color='darkorange', alpha=0.7, edgecolor='black')
plt.title('Minimum Daily Activities', fontweight='bold')
plt.xlabel('Minimum Activities in a Day')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('consistency_features_plot.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to create Resource Features...")

# E. RESOURCE ACCESS PATTERNS (What resources?)
print("\n" + "="*60)
print("E. RESOURCE FEATURES - What resources?")
print("="*60)
resource_features = df.groupby('account').agg({
    'url': 'nunique',        # Total unique URLs accessed
    'port': 'nunique',       # Total unique ports used
}).reset_index()

resource_features.columns = ['account', 'total_unique_urls', 'total_unique_ports']
print(f"Resource features created: {resource_features.shape}")

# Plot Resource Features
print("\nPLOTTING RESOURCE FEATURES")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(resource_features['total_unique_urls'], bins=30, color='darkblue', alpha=0.7, edgecolor='black')
plt.title('Total Unique URLs Accessed', fontweight='bold')
plt.xlabel('Number of Unique URLs')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
plt.hist(resource_features['total_unique_ports'], bins=30, color='darkred', alpha=0.7, edgecolor='black')
plt.title('Total Unique Ports Used', fontweight='bold')
plt.xlabel('Number of Unique Ports')
plt.ylabel('Frequency')

plt.tight_layout()
plt.savefig('resource_features_plot.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to combine all features...")

# COMBINE ALL FEATURES
print("\n" + "="*60)
print("COMBINING ALL FEATURES")
print("="*60)
feature_dfs = [
    volume_features, 
    temporal_features, 
    location_features, 
    consistency_features, 
    resource_features
]

# Merge all features by account
ueba_features = reduce(lambda left, right: pd.merge(left, right, on='account', how='inner'), feature_dfs)

print(f"Final feature matrix: {ueba_features.shape}")
print(f"Features created: {len(ueba_features.columns)}")

# FEATURE SUMMARY
print("\n" + "=" * 60)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 60)
print(f"Total users with features: {len(ueba_features)}")
print(f"Feature categories created:")
print(f"   • Volume Features: 5 features")
print(f"   • Temporal Features: 7 features") 
print(f"   • Location Features: 3 features")
print(f"   • Consistency Features: 4 features")
print(f"   • Resource Features: 2 features")
print(f"   • TOTAL: {len(ueba_features.columns) - 2} behavioral features")  # excluding account and date

# SAVE FEATURES
print("\n💾 SAVING FEATURES...")
ueba_features.to_csv('ueba_behavioral_features.csv', index=False)
print("✅ Features saved as 'ueba_behavioral_features.csv'")

input("\nPress Enter to view final feature distributions...")

# FINAL FEATURE DISTRIBUTION VISUALIZATION
print("\n" + "="*60)
print("FINAL FEATURE DISTRIBUTIONS")
print("="*60)

# Select key features for final visualization
key_features = ['daily_activities', 'unique_urls', 'avg_activity_hour', 
                'weekend_ratio', 'total_unique_ips', 'avg_daily_acts']

for i, feature in enumerate(key_features, 1):
    print(f"\n📊 PLOT {i}: {feature}")
    plt.figure(figsize=(10, 6))
    plt.hist(ueba_features[feature].dropna(), bins=25, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title(f'Distribution: {feature}', fontweight='bold', fontsize=14)
    plt.xlabel(feature, fontweight='bold')
    plt.ylabel('Frequency', fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'final_plot_{i}_{feature}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    if i < len(key_features):
        input(f"Press Enter to view next plot ({i+1}/{len(key_features)})...")

