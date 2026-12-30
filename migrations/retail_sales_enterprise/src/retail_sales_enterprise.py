from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Extract input DataFrames
    sales_df = inputs["Input_Sales"]
    customers_df = inputs["Input_Customers"]
    products_df = inputs["Input_Products"]
    stores_df = inputs["Input_Stores"]

    # Filter Valid Sales
    min_qty = F.lit(parameters.get("MIN_QTY", "1")).cast(DecimalType(9, 0))
    valid_sales_df = sales_df.filter(
        (F.col("quantity") >= min_qty) &
        (F.col("unit_price") > 0)
    )

    # Filter Invalid Sales
    invalid_sales_df = sales_df.filter(
        ~((F.col("quantity") >= min_qty) &
          (F.col("unit_price") > 0))
    )

    # Sort and Deduplicate Transactions
    sorted_sales_df = valid_sales_df.sort(F.col("txn_id"))
    dedup_sales_df = sorted_sales_df.dropDuplicates(["txn_id"])

    # Reformat Sales
    reformatted_sales_df = dedup_sales_df.select(
        F.col("txn_id").alias("txn_id"),
        F.col("store_id").alias("store_id"),
        F.col("customer_id").alias("customer_id"),
        F.col("product_id").alias("product_id"),
        F.year(F.col("txn_date")).cast(DecimalType(4, 0)).alias("txn_year"),
        F.month(F.col("txn_date")).cast(DecimalType(2, 0)).alias("txn_month"),
        F.col("quantity").alias("quantity"),
        (F.col("quantity") * F.col("unit_price")).alias("gross_amount"),
        (F.col("quantity") * F.col("unit_price") * F.col("discount_pct") / 100).alias("discount_amount"),
        (F.col("quantity") * F.col("unit_price") * (100 - F.col("discount_pct")) / 100).alias("net_amount"),
        F.upper(F.col("channel")).alias("channel_group")
    )

    # Join Sales with Customers
    sales_customers_df = reformatted_sales_df.join(
        customers_df,
        on="customer_id",
        how="inner"
    ).select(
        F.col("txn_id"),
        F.col("store_id"),
        F.col("customer_id"),
        F.col("product_id"),
        F.col("txn_year"),
        F.col("txn_month"),
        F.col("quantity"),
        F.col("gross_amount"),
        F.col("discount_amount"),
        F.col("net_amount"),
        F.col("channel_group"),
        F.col("customer_name"),
        F.col("segment"),
        F.col("country")
    )

    # Join Sales with Products
    sales_products_df = sales_customers_df.join(
        products_df,
        on="product_id",
        how="inner"
    ).select(
        F.col("txn_id"),
        F.col("store_id"),
        F.col("customer_id"),
        F.col("product_id"),
        F.col("txn_year"),
        F.col("txn_month"),
        F.col("quantity"),
        F.col("gross_amount"),
        F.col("discount_amount"),
        F.col("net_amount"),
        F.col("channel_group"),
        F.col("customer_name"),
        F.col("segment"),
        F.col("country"),
        F.col("product_name"),
        F.col("category"),
        F.col("cost_price")
    )

    # Reformat Margin
    reformatted_margin_df = sales_products_df.select(
        F.col("customer_id"),
        F.col("product_id"),
        F.col("category"),
        F.col("segment"),
        F.col("quantity"),
        F.col("net_amount"),
        (F.col("net_amount") - F.col("quantity") * F.col("cost_price")).alias("margin_amount")
    )

    # Rollup Customer Product
    customer_product_margin_df = reformatted_margin_df.groupBy(
        "customer_id", "product_id"
    ).agg(
        F.min("category").alias("category"),
        F.min("segment").alias("segment"),
        F.sum("quantity").alias("total_quantity"),
        F.sum("net_amount").alias("total_net_amount"),
        F.sum("margin_amount").alias("total_margin")
    ).select(
        F.col("customer_id"),
        F.col("product_id"),
        F.col("category"),
        F.col("segment"),
        F.col("total_quantity"),
        F.col("total_net_amount"),
        F.col("total_margin")
    )

    # Join Sales with Stores
    sales_stores_df = reformatted_sales_df.join(
        stores_df,
        on="store_id",
        how="inner"
    ).select(
        F.col("txn_id"),
        F.col("store_id"),
        F.col("customer_id"),
        F.col("product_id"),
        F.col("txn_year"),
        F.col("txn_month"),
        F.col("quantity"),
        F.col("gross_amount"),
        F.col("discount_amount"),
        F.col("net_amount"),
        F.col("channel_group"),
        F.col("store_name"),
        F.col("region")
    )

    # Rollup Store Month
    store_monthly_sales_df = sales_stores_df.groupBy(
        "store_id", "txn_year", "txn_month"
    ).agg(
        F.min("store_name").alias("store_name"),
        F.min("region").alias("region"),
        F.count("txn_id").alias("txn_count"),
        F.sum("net_amount").alias("total_net_amount")
    ).select(
        F.col("store_id"),
        F.col("txn_year"),
        F.col("txn_month"),
        F.col("store_name"),
        F.col("region"),
        F.col("txn_count"),
        F.col("total_net_amount")
    )

    # Select Rejected Sales
    rejected_sales_df = invalid_sales_df.select(
        F.col("txn_id"),
        F.col("store_id"),
        F.col("customer_id"),
        F.col("product_id"),
        F.col("txn_date"),
        F.col("quantity"),
        F.col("unit_price"),
        F.col("discount_pct"),
        F.col("channel")
    )

    return {
        "Output_Customer_Product_Margin": customer_product_margin_df,
        "Output_Store_Monthly_Sales": store_monthly_sales_df,
        "Output_Rejected_Sales": rejected_sales_df
    }
