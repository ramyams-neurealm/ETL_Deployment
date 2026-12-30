from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import Any
from decimal import Decimal

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Load source dataframes
    orders_df = inputs["SRC_ORDER"]
    customers_df = inputs["SRC_CUSTOMER"]

    # Join orders with customers on CUSTOMER_ID
    joined_df = orders_df.alias("orders").join(
        customers_df.alias("customers"),
        F.col("orders.CUSTOMER_ID") == F.col("customers.CUSTOMER_ID"),
        "inner"
    )

    # Filter for completed orders and active customers
    filtered_df = joined_df.filter(
        (F.col("orders.ORDER_STATUS") == "COMPLETED") &
        (F.col("customers.ACTIVE_FLAG") == "Y")
    )

    # Derive SALES_MONTH and NET_SALES
    derived_df = filtered_df.withColumn(
        "SALES_MONTH", F.date_trunc('month', F.col("orders.ORDER_DATE"))
    ).withColumn(
        "NET_SALES", F.col("orders.QUANTITY") * F.col("orders.UNIT_PRICE")
    )

    # Aggregate to get TOTAL_NET_SALES
    aggregated_df = derived_df.groupBy(
        "customers.CUSTOMER_ID",
        "customers.CUSTOMER_NAME",
        "customers.REGION",
        "SALES_MONTH"
    ).agg(
        F.sum("NET_SALES").alias("TOTAL_NET_SALES")
    )

    # Select and rename columns to match target schema
    result_df = aggregated_df.select(
        F.col("CUSTOMER_ID").alias("CUSTOMER_ID"),
        F.col("CUSTOMER_NAME").alias("CUSTOMER_NAME"),
        F.col("REGION").alias("REGION"),
        F.col("SALES_MONTH").alias("SALES_MONTH"),
        F.col("TOTAL_NET_SALES").alias("TOTAL_NET_SALES")
    )

    return {"TGT_CUSTOMER_MONTHLY_SALES": result_df}
