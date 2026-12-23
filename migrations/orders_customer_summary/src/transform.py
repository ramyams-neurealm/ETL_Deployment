from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DecimalType
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Extract input DataFrames
    orders_df = inputs["Input_Orders"]
    customers_df = inputs["Input_Customers"]
    
    # Filter completed orders with order_amount >= MIN_ORDER_AMOUNT
    min_order_amount = F.lit(parameters.get("MIN_ORDER_AMOUNT", "100")).cast(DecimalType(18, 2))
    filtered_orders_df = orders_df.filter(
        (F.col("status") == "COMPLETE") &
        (F.col("order_amount") >= min_order_amount)
    )
    
    # Reformat orders
    reformatted_orders_df = filtered_orders_df.select(
        F.col("order_id").alias("order_id"),
        F.col("customer_id").alias("customer_id"),
        F.year(F.col("order_date")).cast(DecimalType(4, 0)).alias("order_year"),
        F.col("order_amount").alias("order_amount"),
        (F.col("order_amount") * F.lit(18) / F.lit(100)).alias("tax_amount")
    )
    
    # Join orders with customers
    joined_df = reformatted_orders_df.join(
        customers_df,
        reformatted_orders_df["customer_id"] == customers_df["customer_id"],
        "inner"
    ).select(
        reformatted_orders_df["order_id"].alias("order_id"),
        reformatted_orders_df["customer_id"].alias("customer_id"),
        reformatted_orders_df["order_year"].alias("order_year"),
        reformatted_orders_df["order_amount"].alias("order_amount"),
        reformatted_orders_df["tax_amount"].alias("tax_amount"),
        customers_df["customer_name"].alias("customer_name"),
        customers_df["country"].alias("country")
    )
    
    # Rollup by customer_id and order_year
    rolled_up_df = joined_df.groupBy(
        "customer_id", "order_year"
    ).agg(
        F.min("customer_name").alias("customer_name"),
        F.min("country").alias("country"),
        F.count("order_id").cast(DecimalType(9, 0)).alias("order_count"),
        F.sum("order_amount").alias("total_amount"),
        F.sum("tax_amount").alias("total_tax")
    )
    
    # Sort by customer_id and order_year
    sorted_df = rolled_up_df.orderBy("customer_id", "order_year")
    
    # Select final columns in target schema order
    result_df = sorted_df.select(
        F.col("customer_id").alias("customer_id"),
        F.col("order_year").alias("order_year"),
        F.col("customer_name").alias("customer_name"),
        F.col("country").alias("country"),
        F.col("order_count").alias("order_count"),
        F.col("total_amount").alias("total_amount"),
        F.col("total_tax").alias("total_tax")
    )
    
    return {"Output_Customer_Year_Summary": result_df}
