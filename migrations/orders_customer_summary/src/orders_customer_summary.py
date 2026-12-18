from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DecimalType
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Extract the source DataFrames
    orders_df = inputs["Input_Orders"]
    customers_df = inputs["Input_Customers"]
    
    # Filter completed orders
    min_order_amount = F.lit(parameters.get("MIN_ORDER_AMOUNT", "100")).cast(DecimalType(18, 2))
    completed_orders_df = orders_df.filter(
        (F.col("status") == "COMPLETE") &
        (F.col("order_amount") >= min_order_amount)
    )
    
    # Reformat orders
    reformatted_orders_df = completed_orders_df.select(
        F.col("order_id"),
        F.col("customer_id"),
        F.year(F.col("order_date")).cast(DecimalType(4, 0)).alias("order_year"),
        F.col("order_amount"),
        (F.col("order_amount") * F.lit(18) / F.lit(100)).alias("tax_amount")
    )
    
    # Join orders with customers
    joined_df = reformatted_orders_df.alias("orders").join(
        customers_df.alias("customers"),
        F.col("orders.customer_id") == F.col("customers.customer_id"),
        "inner"
    ).select(
        F.col("orders.order_id"),
        F.col("orders.customer_id"),
        F.col("orders.order_year"),
        F.col("orders.order_amount"),
        F.col("orders.tax_amount"),
        F.col("customers.customer_name"),
        F.col("customers.country")
    )
    
    # Rollup by customer and year
    rollup_df = joined_df.groupBy("customer_id", "order_year").agg(
        F.min("customer_name").alias("customer_name"),
        F.min("country").alias("country"),
        F.count("order_id").cast(DecimalType(9, 0)).alias("order_count"),
        F.sum("order_amount").alias("total_amount"),
        F.sum("tax_amount").alias("total_tax")
    )
    
    # Sort by customer_id and order_year
    sorted_df = rollup_df.orderBy("customer_id", "order_year")
    
    # Select and return the final DataFrame
    result_df = sorted_df.select(
        F.col("customer_id"),
        F.col("order_year"),
        F.col("customer_name"),
        F.col("country"),
        F.col("order_count"),
        F.col("total_amount"),
        F.col("total_tax")
    )
    
    return {"Output_Customer_Year_Summary": result_df}
