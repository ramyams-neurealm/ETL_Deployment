from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    # Resolve source DataFrame
    src_customer_df = inputs["SRC_CUSTOMER"]
    
    # Direct mapping to target DataFrame
    tgt_customer_status_df = src_customer_df.select(
        F.col("CUSTOMER_ID").alias("CUSTOMER_ID"),
        F.col("CUSTOMER_NAME").alias("CUSTOMER_NAME"),
        F.col("STATUS").alias("STATUS")
    )
    
    return {"TGT_CUSTOMER_STATUS": tgt_customer_status_df}
