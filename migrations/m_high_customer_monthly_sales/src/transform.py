from typing import Any, Dict
from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from decimal import Decimal


def transform(inputs: Dict[str, DataFrame], *, parameters: Dict[str, Any] | None = None) -> Dict[str, DataFrame]:
    parameters = parameters or {}

    # Load source dataframes
    orders_df = inputs["SRC_ORDER"]
    customers_df = inputs["SRC_CUSTOMER"]

    # Join orders with customers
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

    # Derive sales month and net sales
    derived_df = filtered_df.select(
        F.col("customers.CUSTOMER_ID").alias("CUSTOMER_ID"),
        F.col("customers.CUSTOMER_NAME").alias("CUSTOMER_NAME"),
        F.col("customers.REGION").alias("REGION"),
        F.date_trunc('month', F.col("orders.ORDER_DATE")).alias("SALES_MONTH"),
        (F.col("orders.QUANTITY") * F.col("orders.UNIT_PRICE")).alias("NET_SALES")
    )

    # Aggregate to get total net sales per customer per month
    aggregated_df = derived_df.groupBy(
        "CUSTOMER_ID", "CUSTOMER_NAME", "REGION", "SALES_MONTH"
    ).agg(
        F.sum("NET_SALES").alias("TOTAL_NET_SALES")
    )

    # Return the result as a dictionary
    return {"TGT_CUSTOMER_MONTHLY_SALES": aggregated_df.select(
        "CUSTOMER_ID",
        "CUSTOMER_NAME",
        "REGION",
        "SALES_MONTH",
        "TOTAL_NET_SALES"
    )}
