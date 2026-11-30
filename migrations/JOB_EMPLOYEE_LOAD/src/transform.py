from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Extract the source DataFrame
    src_employee_df = inputs["SRC_EMPLOYEE"]
    
    # Apply transformations
    transformed_df = src_employee_df.select(
        F.col("EMP_ID"),
        F.upper(F.col("EMP_NAME")).alias("EMP_NAME"),
        F.col("SALARY")
    )
    
    # Return the transformed DataFrame as the target
    return {"TGT_EMPLOYEE": transformed_df}
