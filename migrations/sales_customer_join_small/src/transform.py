from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Load input DataFrames
    sales_df = inputs["Input_Sales"]
    customers_df = inputs["Input_Customers"]
    
    # Perform the join operation
    joined_df = sales_df.alias("in0").join(
        customers_df.alias("in1"),
        on=F.col("in0.customer_id") == F.col("in1.customer_id"),
        how="inner"
    )
    
    # Select and alias the required columns
    result_df = joined_df.select(
        F.col("in0.txn_id").cast(DecimalType(18, 0)).alias("txn_id"),
        F.col("in0.customer_id").cast(DecimalType(18, 0)).alias("customer_id"),
        F.col("in0.quantity").cast(DecimalType(9, 0)).alias("quantity"),
        F.col("in0.unit_price").cast(DecimalType(18, 2)).alias("unit_price"),
        F.col("in1.customer_name").alias("customer_name"),
        F.col("in1.segment").alias("segment")
    )
    
    return {"Output_Sales_Customer": result_df}
