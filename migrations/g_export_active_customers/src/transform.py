from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    # Normalize parameters
    parameters = parameters or {}
    
    # Extract the source DataFrame
    customers_df = inputs["SRC_CUSTOMERS"]
    
    # Apply filter to select only active customers
    active_customers_df = customers_df.filter(F.col("STATUS") == "ACTIVE")
    
    # Reformat the DataFrame to match the target schema
    reformatted_df = active_customers_df.select(
        F.col("CUSTOMER_ID").alias("CUSTOMER_ID"),
        F.col("EMAIL").alias("EMAIL"),
        F.col("STATUS").alias("CUSTOMER_STATUS")
    )
    
    # Return the result as a dictionary with the target dataset name
    return {"TGT_ACTIVE_CUSTOMERS": reformatted_df}
