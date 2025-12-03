# Databricks notebook source


# Import necessary PySpark functions
from pyspark.sql import functions as F

# --- CONFIGURATION ---
SILVER_TABLE_NAME = "default.customer_shopping_silver"
SALES_GOLD_TABLE_NAME = "default.gold_sales_performance"
CUSTOMER_GOLD_TABLE_NAME = "default.gold_customer_behavior"

print(f"Loading data from Silver Layer table: {SILVER_TABLE_NAME}")

# --- Load the Silver DataFrame ---
try:
    df_silver = spark.read.table(SILVER_TABLE_NAME)
    print(f"Silver DataFrame loaded with {df_silver.count()} rows.")
except Exception as e:
    print(f"Error loading Silver table {SILVER_TABLE_NAME}: {e}")
    raise # Stop if the source data isn't available

# COMMAND ----------



# Assuming 'df_silver' is the DataFrame from Step 1

print("\n--- Creating Gold Table: Sales Performance ---")

# 1. Feature Engineering: Extract time components and calculate total sales price
df_enriched = df_silver.withColumn("sales_price", F.col("price")) \
                       .withColumn("year", F.year(F.col("invoice_date"))) \
                       .withColumn("month", F.month(F.col("invoice_date"))) \
                       .withColumn("day_of_year", F.dayofyear(F.col("invoice_date")))

# 2. Aggregation: Group by Date (Year, Month) and Mall to get key KPIs
df_sales_gold = df_enriched.groupBy("year", "month", "shopping_mall").agg(
    F.countDistinct("invoice_no").alias("Total_Transactions"),
    F.sum("sales_price").alias("Total_Revenue"),
    F.sum("quantity").alias("Total_Quantity_Sold"),
    F.avg("sales_price").alias("Avg_Transaction_Value")
).orderBy("year", "month")

# 3. Save to Gold Layer
print(f"Saving Sales Gold data to: {SALES_GOLD_TABLE_NAME}")
df_sales_gold.write \
    .option("overwriteSchema", "true") \
    .mode("overwrite") \
    .saveAsTable(SALES_GOLD_TABLE_NAME)

print(f"Gold table saved. Final row count: {df_sales_gold.count()}")

# Display the result of this step (First Gold Table)
display(df_sales_gold)

# COMMAND ----------



# Assuming 'df_silver' is the DataFrame from Step 1

print("\n--- Creating Gold Table: Customer Behavior (RFM Features) ---")

# 1. Determine the latest date in the dataset to calculate Recency
# We use a literal date one day after the max date as the "snapshot date"
max_date = df_silver.select(F.max("invoice_date")).collect()[0][0]
SNAPSHOT_DATE = F.lit(max_date).cast("timestamp") + F.expr("interval 1 day")

# 2. Calculate RFM metrics per customer
df_customer_gold = df_silver.groupBy("customer_id").agg(
    # Recency: Days since last purchase
    F.datediff(SNAPSHOT_DATE, F.max("invoice_date")).alias("Recency_Days"),
    
    # Frequency: Total number of unique invoices (transactions)
    F.countDistinct("invoice_no").alias("Frequency_Transactions"),
    
    # Monetary: Total spent by the customer over the entire period
    F.sum("price").alias("Monetary_Value_Total"),
    
    # Other useful features
    F.avg("age").alias("Avg_Age"), # Average age (useful for consistency check)
    F.count("*").alias("Total_Items_Purchased_Count") # Total count of line items
)

# 3. Save to Gold Layer
print(f"Saving Customer Gold data to: {CUSTOMER_GOLD_TABLE_NAME}")
df_customer_gold.write \
    .option("overwriteSchema", "true") \
    .mode("overwrite") \
    .saveAsTable(CUSTOMER_GOLD_TABLE_NAME)

print(f"Gold table saved. Final row count: {df_customer_gold.count()}")

# Display the result of this step (Second Gold Table)
display(df_customer_gold)

# COMMAND ----------



# Assuming 'df_silver' is the DataFrame loaded in Step 1

print("\n--- Creating Gold Table: Product Performance ---")

df_product_gold = df_silver.groupBy("category", "shopping_mall").agg(
    # Aggregations
    F.countDistinct("invoice_no").alias("Total_Transactions"),
    F.sum("quantity").alias("Total_Quantity_Sold"),
    F.sum("price").alias("Total_Revenue"),
    F.avg("price").alias("Avg_Price_Per_Transaction"),
    
    # Feature: Identify the number of unique customers who bought this category/mall combination
    F.countDistinct("customer_id").alias("Unique_Customers")
).orderBy(F.desc("Total_Revenue"))

# Save to Gold Layer
OUTPUT_TABLE_NAME = "default.gold_product_performance"
print(f"Saving Product Gold data to: {OUTPUT_TABLE_NAME}")

df_product_gold.write \
    .option("overwriteSchema", "true") \
    .mode("overwrite") \
    .saveAsTable(OUTPUT_TABLE_NAME)

print(f"Gold table saved. Final row count: {df_product_gold.count()}")

# Display the result of this step (Third Gold Table)
display(df_product_gold)

# COMMAND ----------

# --- GOLD TABLE 3: Customer-Level RFM-style Summary ---

# 1) Base aggregations per customer
customer_base_df = (
    silver_enriched_df
    .groupBy("customer_id")
    .agg(
        F.countDistinct("invoice_no").alias("total_orders"),
        F.sum("quantity").alias("total_quantity"),
        F.sum("total_amount").alias("total_revenue"),
        F.min("invoice_date").alias("first_purchase_date"),
        F.max("invoice_date").alias("last_purchase_date"),
        F.avg("age").alias("avg_age")  # in case age varies / missing
    )
)

# 2) Add Recency (days since last purchase)
today_date = F.current_date()

customer_rfm_df = (
    customer_base_df
    .withColumn(
        "recency_days",
        F.datediff(today_date, F.col("last_purchase_date"))
    )
    .withColumn(
        "avg_order_value",
        F.col("total_revenue") / F.col("total_orders")
    )
)

print(f"Gold 3 - customer_rfm_df row count: {customer_rfm_df.count()}")

display(customer_rfm_df.orderBy(F.col("total_revenue").desc()).limit(50))

# Save as Delta table
try:
    customer_rfm_df.write \
        .option("overwriteSchema", "true") \
        .mode("overwrite") \
        .saveAsTable(GOLD_CUSTOMER_RFM)

    print(f"SUCCESS: Gold table created: {GOLD_CUSTOMER_RFM}")
except Exception as e:
    print(f"ERROR saving Gold table {GOLD_CUSTOMER_RFM}: {e}")
