import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# LOAD DATASET
print("LOADING DATASET")
df = pd.read_csv('UEBA_dataset.csv')

# DATA QUALITY CHECK
print("DATA QUALITY CHECK")

print(f"Missing values:\n{df.isnull().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
# Remove duplicates if any
if df.duplicated().sum() > 0:
    df = df.drop_duplicates()
    print(f"Duplicates removed. New shape: {df.shape}")

input("\nPress Enter to  Unique Values Analysis...")

# UNIQUE VALUES ANALYSIS

print("UNIQUE VALUES ANALYSIS")
print(f"Unique users: {df['account'].nunique()}")
print(f"Unique IP addresses: {df['IP'].nunique()}")
print(f"Unique URLs accessed: {df['url'].nunique()}")
print(f"Unique switch IPs: {df['switchIP'].nunique()}")
print(f"VLANs: {sorted(df['vlan'].unique())}")

input("\nPress Enter  to Time Analysis...")

# TIME ANALYSIS

print("TIME ANALYSIS")
df['time'] = pd.to_datetime(df['time'], format='%d-%m-%Y %H:%M')
df['date'] = df['time'].dt.date
df['hour'] = df['time'].dt.hour
df['day_of_week'] = df['time'].dt.day_name()

print(f"Time range: {df['time'].min()} to {df['time'].max()}")
print(f"Total days: {(df['time'].max() - df['time'].min()).days} days")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Records per day: {df.groupby('date').size().mean():.1f}")

input("\nPress Enter to  User Behavior Patterns...")

# USER BEHAVIOR PATTERNS

print("USER BEHAVIOR PATTERNS")
user_activity = df['account'].value_counts()
print(f"Most active user: {user_activity.index[0]} ({user_activity.iloc[0]} activities)")
print(f"Average activities per user: {user_activity.mean():.1f}")
print(f"Activity distribution:")
print(f"  - Min: {user_activity.min()} activities")
print(f"  - Max: {user_activity.max()} activities")
print(f"  - Std: {user_activity.std():.1f}")

input("\nPress Enter to view Top 10 Users by Activity...")

# VISUALIZATIONS - INDIVIDUAL PLOTS

# Create outputs directory
os.makedirs('outputs', exist_ok=True)
plt.style.use('seaborn-v0_8')

# Plot 1: Top 10 Users by Activity

print("PLOT 1: Top 10 Users by Activity Count")
plt.figure(figsize=(12, 6))
user_activity.head(10).plot(kind='bar', color='skyblue')
plt.title('Top 10 Users by Activity Count', fontweight='bold', fontsize=14)
plt.ylabel('Number of Activities')
plt.xlabel('User Accounts')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/plot1_user_activity.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Daily Activity Pattern...")

# Plot 2: Daily Activity Pattern

print("PLOT 2: Daily Activity Pattern")
plt.figure(figsize=(12, 6))
daily_activity = df.groupby('date').size()
plt.plot(daily_activity.index, daily_activity.values, marker='o', linewidth=2, color='green')
plt.title('Daily Activity Pattern', fontweight='bold', fontsize=14)
plt.ylabel('Activities per Day')
plt.xlabel('Date')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/plot2_daily_activity.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Activity by Hour of Day...")

# Plot 3: Activity by Hour of Day

print("PLOT 3: Activity by Hour of Day")
plt.figure(figsize=(12, 6))
hourly_activity = df['hour'].value_counts().sort_index()
plt.bar(hourly_activity.index, hourly_activity.values, color='lightcoral', alpha=0.7)
plt.title('Activity by Hour of Day', fontweight='bold', fontsize=14)
plt.xlabel('Hour of Day')
plt.ylabel('Activity Count')
plt.xticks(range(0, 24, 2))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/plot3_hourly_activity.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Top URLs Accessed...")

# Plot 4: Top URLs Accessed
print("PLOT 4: Top URLs Accessed")
plt.figure(figsize=(12, 6))
top_urls = df['url'].value_counts().head(10)
short_urls = [url[:30] + '...' if len(url) > 30 else url for url in top_urls.index]
plt.bar(range(len(top_urls)), top_urls.values, color='lightgreen', alpha=0.7)
plt.title('Top 10 Most Accessed URLs', fontweight='bold', fontsize=14)
plt.ylabel('Access Count')
plt.xlabel('URLs')
plt.xticks(range(len(top_urls)), short_urls, rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/plot4_top_urls.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Activity by Day of Week...")

# Plot 5: Activity by Day of Week

print("PLOT 5: Activity by Day of Week")
plt.figure(figsize=(10, 6))
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_activity = df['day_of_week'].value_counts()
dow_activity = dow_activity.reindex(day_order)
plt.bar(dow_activity.index, dow_activity.values, color='purple', alpha=0.7)
plt.title('Activity by Day of Week', fontweight='bold', fontsize=14)
plt.xlabel('Day of Week')
plt.ylabel('Activity Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/plot5_dow_activity.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Network IP Usage Distribution...")

# Plot 6: Network IP Usage Distribution
print("PLOT 6: Network IP Usage Distribution")
plt.figure(figsize=(12, 6))
ip_usage = df['IP'].value_counts().head(15)
plt.bar(range(len(ip_usage)), ip_usage.values, color='orange', alpha=0.7)
plt.title('Top 15 Most Used IP Addresses', fontweight='bold', fontsize=14)
plt.ylabel('Usage Count')
plt.xlabel('IP Addresses')
plt.xticks(range(len(ip_usage)), [ip[:15] + '...' for ip in ip_usage.index], rotation=45)
plt.tight_layout()
plt.savefig('outputs/plot6_ip_usage.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view Port Usage Distribution...")

# Plot 7: Port Usage Distribution
print("PLOT 7: Port Usage Distribution")

plt.figure(figsize=(12, 6))
port_usage = df['port'].value_counts().head(15)
plt.bar(range(len(port_usage)), port_usage.values, color='brown', alpha=0.7)
plt.title('Top 15 Most Used Ports', fontweight='bold', fontsize=14)
plt.ylabel('Usage Count')
plt.xlabel('Port Numbers')
plt.xticks(range(len(port_usage)), port_usage.index, rotation=45)
plt.tight_layout()
plt.savefig('outputs/plot7_port_usage.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view User Activity Distribution...")

# Plot 8: User Activity Distribution (Histogram)
print("PLOT 8: User Activity Distribution")
plt.figure(figsize=(12, 6))
plt.hist(user_activity.values, bins=30, color='blue', alpha=0.7, edgecolor='black')
plt.title('Distribution of User Activities', fontweight='bold', fontsize=14)
plt.xlabel('Number of Activities per User')
plt.ylabel('Number of Users')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/plot8_activity_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

input("\nPress Enter to view statistics...")

# SUMMARY STATISTICS

print("SUMMARY STATISTICS")
print("Dataset Overview:")
print(f"   • Total records: {len(df):,}")
print(f"   • Unique users: {df['account'].nunique()}")
print(f"   • Time period: {(df['time'].max() - df['time'].min()).days} days")
print(f"   • Data coverage: {df['date'].min()} to {df['date'].max()}")

print(f"\nNetwork Activity:")
print(f"   • Unique IP addresses: {df['IP'].nunique()}")
print(f"   • Unique URLs accessed: {df['url'].nunique()}")
print(f"   • Network switches: {df['switchIP'].nunique()}")
print(f"   • VLANs: {sorted(df['vlan'].unique())}")

print(f"\nUser Behavior:")
print(f"   • Most active user: {user_activity.index[0]}")
print(f"   • Average activities/user: {user_activity.mean():.1f}")
print(f"   • Peak activity hour: {hourly_activity.idxmax()}:00")
print(f"   • Most active day: {dow_activity.idxmax()}")
