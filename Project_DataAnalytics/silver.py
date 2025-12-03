# Databricks notebook source
# Import necessary PySpark functions and types
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, DoubleType, DateType

# --- CONFIGURATION ---
INPUT_TABLE_NAME = "customer_shopping_fraud_clean_ids_no_fraud_column"
OUTPUT_TABLE_NAME = "default.customer_shopping_silver" # Use 'default.' or your custom database name

print(f"Starting Silver Layer transformation for table: {INPUT_TABLE_NAME}")

# --- STEP 1: Load Data from Bronze Layer ---
try:
    df = spark.read.table(INPUT_TABLE_NAME)
    print(f"Initial row count: {df.count()}")
except Exception as e:
    # Handle the case where the input table is not found
    print(f"Error loading input table {INPUT_TABLE_NAME}: {e}")
    # Display a relevant image for error/data issue
    # 
    raise # Stop execution if data cannot be loaded

# --- STEP 2: Handle Duplicates ---
df_no_duplicates = df.dropDuplicates()
duplicates_removed = df.count() - df_no_duplicates.count()
print(f"Rows removed due to duplication: {duplicates_removed}")

# --- STEP 3: Data Type Standardization (Schema Enforcement) ---

# Casting 'quantity' and 'age' to LongType for maximum compatibility with
# existing Delta tables and general best practice in PySpark for large integers.
df_casted = df_no_duplicates.withColumn(
    "invoice_date",
    # Convert string to date, assuming 'dd-MM-yyyy' format from sample data
    F.to_date(F.col("invoice_date"), "dd-MM-yyyy")
).withColumn(
    "age",
    F.col("age").cast(LongType())
).withColumn(
    "quantity",
    F.col("quantity").cast(LongType())
).withColumn(
    "price",
    F.col("price").cast(DoubleType())
)

# --- STEP 4: Anomaly and Outlier Filtering (Data Quality) ---

# 4a. Filter for valid transactions (quantity and price must be positive)
df_valid_transactions = df_casted.filter(
    (F.col("quantity") > 0) & (F.col("price") > 0)
)
anomalies_removed_txn = df_casted.count() - df_valid_transactions.count()
print(f"Rows removed (non-positive quantity/price): {anomalies_removed_txn}")

# 4b. Filter for a realistic age range (15 to 100)
df_final_clean = df_valid_transactions.filter(
    (F.col("age") >= 15) & (F.col("age") <= 100)
)
anomalies_removed_age = df_valid_transactions.count() - df_final_clean.count()
print(f"Rows removed (unrealistic age): {anomalies_removed_age}")

print(f"Final clean row count: {df_final_clean.count()}")

# --- STEP 5: Save the Cleaned Data (Silver Layer Output) ---

# Critical fix for [DELTA_FAILED_TO_MERGE_FIELDS]:
# Use .option("overwriteSchema", "true") to explicitly tell Delta Lake
# that the new DataFrame schema should replace the old table schema during overwrite.
try:
    df_final_clean.write \
        .option("overwriteSchema", "true") \
        .mode("overwrite") \
        .saveAsTable(OUTPUT_TABLE_NAME)

    print(f"\nSUCCESS: Silver Layer table created at {OUTPUT_TABLE_NAME}")
    
    # --- Display the Result ---
    # In a Databricks notebook, display is the preferred way to show a DataFrame
    display(df_final_clean)

except Exception as e:
    print(f"\nERROR saving table {OUTPUT_TABLE_NAME}: {e}")
    print("Please verify your table name includes the database (e.g., 'default.tablename') and you have write permissions.")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType, DoubleType

# Define the schema to accurately load the raw data
raw_schema = StructType([
    StructField("invoice_no", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("gender", StringType(), True),
    StructField("age", StringType(), True),
    StructField("category", StringType(), True),
    StructField("quantity", StringType(), True),
    StructField("price", StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("invoice_date", StringType(), True),
    StructField("shopping_mall", StringType(), True)
])

# Load the Bronze table. This DataFrame 'df' is used in all following cells.
df = spark.read.table("customer_shopping_fraud_clean_ids_no_fraud_column")

print(f"Bronze DataFrame 'df' loaded successfully with {df.count()} records.")
display(df)

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import LongType, DoubleType

# NOTE: Requires 'df' to be defined in block 1.

print("--- AUDIT: INVALID RECORDS (EXCLUDED DATA) ---")

# --- Preparation: Cast and Define Filters ---
df_casted = df.withColumn("age_num", F.col("age").cast(LongType())) \
              .withColumn("quantity_num", F.col("quantity").cast(LongType())) \
              .withColumn("price_num", F.col("price").cast(DoubleType()))

# 1. Invalid Price/Quantity (non-positive, or nulls)
invalid_transactions = (F.col("quantity_num").isNull()) | (F.col("price_num").isNull()) | \
                       (F.col("quantity_num") <= 0) | (F.col("price_num") <= 0)

# 2. Invalid Age (Age outside 15-100 range, or nulls)
invalid_age = (F.col("age_num").isNull()) | \
              (F.col("age_num") < 15) | (F.col("age_num") > 100)

# --- 3. Filter for all invalid records ---
df_invalid_records_viz = df_casted.filter(invalid_transactions | invalid_age)

# --- Visualization Preparation (Summary Table) ---
df_invalid_summary = df_invalid_records_viz.withColumn(
    "Removal_Reason", 
    F.when(invalid_age, "Invalid Age (Out of Range)").otherwise("Invalid Price/Quantity (<=0)")
).groupBy("Removal_Reason").count().withColumnRenamed("count", "Records_Removed")

print(f"Total Invalid Records Found: {df_invalid_records_viz.count()}")
print("\nSummary of Records Removed by Reason:")
display(df_invalid_summary)

display(df_invalid_records_viz)