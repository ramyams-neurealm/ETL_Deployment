from typing import Any, Dict
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DecimalType

def transform(inputs: Dict[str, DataFrame], *, parameters: Dict[str, Any] = None) -> Dict[str, DataFrame]:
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
    dedup_sales_df = valid_sales_df.orderBy(F.col("txn_id")).dropDuplicates(["txn_id"])

    # Reformat Sales
    reformatted_sales_df = dedup_sales_df.select(
        F.col("txn_id"),
        F.col("store_id"),
        F.col("customer_id"),
        F.col("product_id"),
        F.year(F.col("txn_date")).cast(DecimalType(4, 0)).alias("txn_year"),
        F.month(F.col("txn_date")).cast(DecimalType(2, 0)).alias("txn_month"),
        F.col("quantity"),
        (F.col("quantity") * F.col("unit_price")).alias("gross_amount"),
        (F.col("quantity") * F.col("unit_price") * F.col("discount_pct") / 100).alias("discount_amount"),
        (F.col("quantity") * F.col("unit_price") * (100 - F.col("discount_pct")) / 100).alias("net_amount"),
        F.upper(F.col("channel")).alias("channel_group")
    )

    # Join Sales with Customers
    sales_customers_df = reformatted_sales_df.alias("sales").join(
        customers_df.alias("cust"),
        F.col("sales.customer_id") == F.col("cust.customer_id"),
        "inner"
    ).select(
        F.col("sales.txn_id"),
        F.col("sales.store_id"),
        F.col("sales.customer_id"),
        F.col("sales.product_id"),
        F.col("sales.txn_year"),
        F.col("sales.txn_month"),
        F.col("sales.quantity"),
        F.col("sales.gross_amount"),
        F.col("sales.discount_amount"),
        F.col("sales.net_amount"),
        F.col("sales.channel_group"),
        F.col("cust.customer_name"),
        F.col("cust.segment"),
        F.col("cust.country")
    )

    # Join Sales with Products
    sales_products_df = sales_customers_df.alias("sales").join(
        products_df.alias("prod"),
        F.col("sales.product_id") == F.col("prod.product_id"),
        "inner"
    ).select(
        F.col("sales.txn_id"),
        F.col("sales.store_id"),
        F.col("sales.customer_id"),
        F.col("sales.product_id"),
        F.col("sales.txn_year"),
        F.col("sales.txn_month"),
        F.col("sales.quantity"),
        F.col("sales.gross_amount"),
        F.col("sales.discount_amount"),
        F.col("sales.net_amount"),
        F.col("sales.channel_group"),
        F.col("sales.customer_name"),
        F.col("sales.segment"),
        F.col("sales.country"),
        F.col("prod.product_name"),
        F.col("prod.category"),
        F.col("prod.cost_price")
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
    )

    # Join Sales with Stores
    sales_stores_df = reformatted_sales_df.alias("sales").join(
        stores_df.alias("store"),
        F.col("sales.store_id") == F.col("store.store_id"),
        "inner"
    ).select(
        F.col("sales.txn_id"),
        F.col("sales.store_id"),
        F.col("sales.customer_id"),
        F.col("sales.product_id"),
        F.col("sales.txn_year"),
        F.col("sales.txn_month"),
        F.col("sales.quantity"),
        F.col("sales.gross_amount"),
        F.col("sales.discount_amount"),
        F.col("sales.net_amount"),
        F.col("sales.channel_group"),
        F.col("store.store_name"),
        F.col("store.region")
    )

    # Rollup Store Month
    store_monthly_sales_df = sales_stores_df.groupBy(
        "store_id", "txn_year", "txn_month"
    ).agg(
        F.min("store_name").alias("store_name"),
        F.min("region").alias("region"),
        F.count("txn_id").alias("txn_count"),
        F.sum("net_amount").alias("total_net_amount")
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
