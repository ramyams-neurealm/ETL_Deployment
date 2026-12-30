from pyspark.sql import DataFrame
from typing import Any, Dict
import pyspark.sql.functions as F

def transform(inputs: Dict[str, DataFrame], *, parameters: Dict[str, Any] | None = None) -> Dict[str, DataFrame]:
    # Resolve the source DataFrame
    customers_df = inputs["SRC_CUSTOMER"]
    
    # Direct mapping to target schema
    tgt_customer_status_df = customers_df.select(
        F.col("CUSTOMER_ID").alias("CUSTOMER_ID"),
        F.col("CUSTOMER_NAME").alias("CUSTOMER_NAME"),
        F.col("STATUS").alias("STATUS")
    )
    
    return {"TGT_CUSTOMER_STATUS": tgt_customer_status_df}
