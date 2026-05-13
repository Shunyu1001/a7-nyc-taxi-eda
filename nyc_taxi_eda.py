from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, dayofweek, avg, count, when, lit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import boto3

spark = SparkSession.builder.appName("NYC-Taxi-EDA").getOrCreate()

S3_BUCKET = "aws-logs-830321411838-us-east-1"
S3_PREFIX = "nyc-taxi-eda-outputs"

def upload_to_s3(local_path, s3_key):
    s3 = boto3.client('s3')
    s3.upload_file(local_path, S3_BUCKET, f"{S3_PREFIX}/{s3_key}")
    print(f"Uploaded to s3://{S3_BUCKET}/{S3_PREFIX}/{s3_key}")

df = spark.read.parquet("s3://aws-logs-830321411838-us-east-1/nyc-taxi-data/yellow_tripdata_2015-01.parquet")
df.cache()
record_count = df.count()
print(f"Total records: {record_count}")
df.printSchema()

# Viz 1: Tip Distribution
tip_data = df.filter((col("tip_amount") >= 0) & (col("tip_amount") <= 20)).select("tip_amount").sample(fraction=0.01, seed=42).toPandas()
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(tip_data["tip_amount"], bins=50, color="steelblue", edgecolor="white", alpha=0.8)
ax.set_xlabel("Tip Amount ($)", fontsize=12)
ax.set_ylabel("Frequency", fontsize=12)
ax.set_title("Distribution of Tip Amounts (Jan 2015)", fontsize=14)
median_tip = tip_data["tip_amount"].median()
ax.axvline(median_tip, color="red", linestyle="--", label=f'Median: ${median_tip:.2f}')
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("/tmp/viz1.png", dpi=150)
plt.close()
upload_to_s3("/tmp/viz1.png", "viz1_tip_distribution.png")

# Viz 2: Tip by Hour
hourly = df.filter(col("tip_amount") >= 0).withColumn("pickup_hour", hour("tpep_pickup_datetime")).groupBy("pickup_hour").agg(avg("tip_amount").alias("avg_tip"), count("*").alias("trip_count")).orderBy("pickup_hour").toPandas()
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.bar(hourly["pickup_hour"], hourly["avg_tip"], color="steelblue", alpha=0.7)
ax1.set_xlabel("Hour of Day", fontsize=12)
ax1.set_ylabel("Average Tip ($)", fontsize=12, color="steelblue")
ax1.set_title("Average Tip and Trip Volume by Hour (Jan 2015)", fontsize=14)
ax1.set_xticks(range(0, 24))
ax2 = ax1.twinx()
ax2.plot(hourly["pickup_hour"], hourly["trip_count"], color="coral", linewidth=2, marker="o", markersize=4)
ax2.set_ylabel("Number of Trips", fontsize=12, color="coral")
plt.tight_layout()
plt.savefig("/tmp/viz2.png", dpi=150)
plt.close()
upload_to_s3("/tmp/viz2.png", "viz2_tip_by_hour.png")

# Viz 3: Tip by Payment Type
pay = df.filter(col("tip_amount") >= 0).groupBy("payment_type").agg(avg("tip_amount").alias("avg_tip"), count("*").alias("trip_count"), avg(when(col("tip_amount") > 0, 1).otherwise(0)).alias("tip_rate")).orderBy("payment_type").toPandas()
labels = {1: "Credit Card", 2: "Cash", 3: "No Charge", 4: "Dispute", 5: "Unknown"}
pay["label"] = pay["payment_type"].map(labels)
pay = pay.dropna(subset=["label"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
colors = ["steelblue", "coral", "seagreen", "gold", "mediumpurple"]
ax1.bar(pay["label"], pay["avg_tip"], color=colors[:len(pay)])
ax1.set_ylabel("Average Tip ($)", fontsize=12)
ax1.set_title("Average Tip by Payment Type", fontsize=14)
ax1.tick_params(axis='x', rotation=15)
ax2.bar(pay["label"], pay["tip_rate"] * 100, color=colors[:len(pay)])
ax2.set_ylabel("Tipping Rate (%)", fontsize=12)
ax2.set_title("Tipping Rate by Payment Type", fontsize=14)
ax2.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig("/tmp/viz3.png", dpi=150)
plt.close()
upload_to_s3("/tmp/viz3.png", "viz3_tip_by_payment.png")

# Viz 4: Tip vs Distance
dist = df.filter((col("tip_amount") >= 0) & (col("tip_amount") <= 30) & (col("trip_distance") > 0) & (col("trip_distance") <= 30)).select("trip_distance", "tip_amount").sample(fraction=0.005, seed=42).toPandas()
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(dist["trip_distance"], dist["tip_amount"], alpha=0.1, s=3, color="steelblue")
ax.set_xlabel("Trip Distance (miles)", fontsize=12)
ax.set_ylabel("Tip Amount ($)", fontsize=12)
ax.set_title("Tip Amount vs Trip Distance (Jan 2015)", fontsize=14)
bins = np.arange(0, 31, 1)
dist["dist_bin"] = np.digitize(dist["trip_distance"], bins)
binned = dist.groupby("dist_bin")["tip_amount"].mean()
valid = [b for b in binned.index if b < len(bins)]
ax.plot([bins[b] for b in valid], [binned[b] for b in valid], color="red", linewidth=2, label="Binned Average")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("/tmp/viz4.png", dpi=150)
plt.close()
upload_to_s3("/tmp/viz4.png", "viz4_tip_vs_distance.png")

# Viz 5: Tip % by Day of Week
dow = df.filter((col("tip_amount") >= 0) & (col("fare_amount") > 1)).withColumn("day_of_week", dayofweek("tpep_pickup_datetime")).withColumn("tip_pct", col("tip_amount") / col("fare_amount") * 100).filter(col("tip_pct") <= 100).groupBy("day_of_week").agg(avg("tip_pct").alias("avg_tip_pct"), count("*").alias("trip_count")).orderBy("day_of_week").toPandas()
day_labels = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
dow["day_name"] = dow["day_of_week"].map(day_labels)
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(dow["day_name"], dow["avg_tip_pct"], color="steelblue", alpha=0.8, edgecolor="white")
ax.set_xlabel("Day of Week", fontsize=12)
ax.set_ylabel("Average Tip Percentage (%)", fontsize=12)
ax.set_title("Average Tip Percentage by Day of Week (Jan 2015)", fontsize=14)
for bar, val in zip(bars, dow["avg_tip_pct"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, f"{val:.1f}%", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("/tmp/viz5.png", dpi=150)
plt.close()
upload_to_s3("/tmp/viz5.png", "viz5_tip_pct_by_day.png")

# Summary stats
stats = df.select("fare_amount", "tip_amount", "trip_distance", "passenger_count", "total_amount").describe().toPandas()
print(stats.to_string())
cc = df.filter(col("payment_type") == 1)
cc_count = cc.count()
cc_avg = cc.agg(avg('tip_amount')).collect()[0][0]
print(f"Credit card trips: {cc_count}, Avg tip: ${cc_avg:.2f}")
with open("/tmp/stats.txt", "w") as f:
    f.write(f"Total records: {record_count}\nCC trips: {cc_count}\nCC avg tip: ${cc_avg:.2f}\n")
    f.write(stats.to_string())
upload_to_s3("/tmp/stats.txt", "summary_stats.txt")

spark.stop()
print("All done!")
