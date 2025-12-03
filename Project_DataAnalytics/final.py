# Databricks notebook source


from pyspark.sql import functions as F

# Load Gold Sales & Customer tables
sales_df = spark.table("default.gold_sales_performance")
customer_df = spark.table("default.gold_customer_behavior")

# 1. Sales Summary: Total Revenue & Total Transactions
sales_summary = (
    sales_df
    .agg(
        F.sum("Total_Revenue").alias("Total_Revenue"),
        F.sum("Total_Transactions").alias("Total_Transactions")
    )
)

# 2. Customer Summary: Avg Recency
customer_summary = (
    customer_df
    .agg(
        F.avg("Recency_Days").alias("Avg_Customer_Recency")
    )
)

# 3. Cross join - combine both
kpi_df = sales_summary.crossJoin(customer_summary)

display(kpi_df)


# COMMAND ----------



from pyspark.sql import functions as F

sales_df = spark.table("default.gold_sales_performance")

monthly_df = (
    sales_df
    .withColumn(
        "Year_Month",
        F.concat_ws(
            "-",
            F.col("year").cast("string"),
            F.lpad(F.col("month").cast("string"), 2, "0")
        )
    )
    .groupBy("Year_Month")
    .agg(
        F.sum("Total_Revenue").alias("Total_Revenue"),
        F.sum("Total_Transactions").alias("Total_Transactions")
    )
    .orderBy("Year_Month")
)

display(monthly_df)


# COMMAND ----------




product_df = spark.table("default.gold_product_performance")

category_revenue_df = (
    product_df
    .groupBy("category")
    .agg(
        F.sum("Total_Revenue").alias("Category_Total_Revenue")
    )
    .orderBy(F.col("Category_Total_Revenue").desc())
)

display(category_revenue_df)


# COMMAND ----------

silver_df = spark.table("default.customer_shopping_silver")

loyalty_df = (
    silver_df
    .groupBy("category")
    .agg(
        # Avg Transaction Value = SUM(qty * price) / COUNT(DISTINCT invoice)
        (F.sum(F.col("quantity") * F.col("price")) /
         F.countDistinct("invoice_no")).alias("Avg_Transaction_Value"),

        # Avg Transactions per Customer = Count(distinct invoices) / Count(distinct customers)
        (F.countDistinct("invoice_no") /
         F.countDistinct("customer_id")).alias("Avg_Transactions_Per_Customer"),

        # Total unique customers
        F.countDistinct("customer_id").alias("Unique_Customers_Count"),

        # Total revenue for category
        F.sum(F.col("quantity") * F.col("price")).alias("Category_Total_Revenue")
    )
    .orderBy(F.col("Avg_Transaction_Value").desc())
)

display(loyalty_df)
