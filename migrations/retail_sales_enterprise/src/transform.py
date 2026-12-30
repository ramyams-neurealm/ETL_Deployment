from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType
from typing import Any

def transform(inputs: dict[str, DataFrame], *, parameters: dict[str, Any] | None = None) -> dict[str, DataFrame]:
    parameters = parameters or {}
    
    # Extract parameters
    min_qty = F.lit(parameters.get("MIN_QTY", "1")).cast(DecimalType(9, 0))

    # Source DataFrames
    sales_df = inputs["Input_Sales"]
    customers_df = inputs["Input_Customers"]
    products_df = inputs["Input_Products"]
    stores_df = inputs["Input_Stores"]

    # Filter Valid Sales
    valid_sales_df = sales_df.filter(
        (F.col("quantity") >= min_qty) &
        (F.col("unit_price") > 0)
    )

    # Filter Invalid Sales
    invalid_sales_df = sales_df.filter(
        ~((F.col("quantity") >= min_qty) &
          (F.col("unit_price") > 0))
    )

    # Sort by txn_id and deduplicate
    sorted_sales_df = valid_sales_df.orderBy(F.col("txn_id"))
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
    sales_customers_df = reformatted_sales_df.alias("sales").join(
        customers_df.alias("customers"),
        F.col("sales.customer_id") == F.col("customers.customer_id"),
        "inner"
    ).select(
        F.col("sales.txn_id").alias("txn_id"),
        F.col("sales.store_id").alias("store_id"),
        F.col("sales.customer_id").alias("customer_id"),
        F.col("sales.product_id").alias("product_id"),
        F.col("sales.txn_year").alias("txn_year"),
        F.col("sales.txn_month").alias("txn_month"),
        F.col("sales.quantity").alias("quantity"),
        F.col("sales.gross_amount").alias("gross_amount"),
        F.col("sales.discount_amount").alias("discount_amount"),
        F.col("sales.net_amount").alias("net_amount"),
        F.col("sales.channel_group").alias("channel_group"),
        F.col("customers.customer_name").alias("customer_name"),
        F.col("customers.segment").alias("segment"),
        F.col("customers.country").alias("country")
    )

    # Join Sales with Products
    sales_products_df = sales_customers_df.alias("sales").join(
        products_df.alias("products"),
        F.col("sales.product_id") == F.col("products.product_id"),
        "inner"
    ).select(
        F.col("sales.txn_id").alias("txn_id"),
        F.col("sales.store_id").alias("store_id"),
        F.col("sales.customer_id").alias("customer_id"),
        F.col("sales.product_id").alias("product_id"),
        F.col("sales.txn_year").alias("txn_year"),
        F.col("sales.txn_month").alias("txn_month"),
        F.col("sales.quantity").alias("quantity"),
        F.col("sales.gross_amount").alias("gross_amount"),
        F.col("sales.discount_amount").alias("discount_amount"),
        F.col("sales.net_amount").alias("net_amount"),
        F.col("sales.channel_group").alias("channel_group"),
        F.col("sales.customer_name").alias("customer_name"),
        F.col("sales.segment").alias("segment"),
        F.col("sales.country").alias("country"),
        F.col("products.product_name").alias("product_name"),
        F.col("products.category").alias("category"),
        F.col("products.cost_price").alias("cost_price")
    )

    # Reformat Margin
    reformatted_margin_df = sales_products_df.select(
        F.col("customer_id").alias("customer_id"),
        F.col("product_id").alias("product_id"),
        F.col("category").alias("category"),
        F.col("segment").alias("segment"),
        F.col("quantity").alias("quantity"),
        F.col("net_amount").alias("net_amount"),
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
        F.col("customer_id").alias("customer_id"),
        F.col("product_id").alias("product_id"),
        F.col("category").alias("category"),
        F.col("segment").alias("segment"),
        F.col("total_quantity").alias("total_quantity"),
        F.col("total_net_amount").alias("total_net_amount"),
        F.col("total_margin").alias("total_margin")
    )

    # Join Sales with Stores
    sales_stores_df = reformatted_sales_df.alias("sales").join(
        stores_df.alias("stores"),
        F.col("sales.store_id") == F.col("stores.store_id"),
        "inner"
    ).select(
        F.col("sales.txn_id").alias("txn_id"),
        F.col("sales.store_id").alias("store_id"),
        F.col("sales.customer_id").alias("customer_id"),
        F.col("sales.product_id").alias("product_id"),
        F.col("sales.txn_year").alias("txn_year"),
        F.col("sales.txn_month").alias("txn_month"),
        F.col("sales.quantity").alias("quantity"),
        F.col("sales.gross_amount").alias("gross_amount"),
        F.col("sales.discount_amount").alias("discount_amount"),
        F.col("sales.net_amount").alias("net_amount"),
        F.col("sales.channel_group").alias("channel_group"),
        F.col("stores.store_name").alias("store_name"),
        F.col("stores.region").alias("region")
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
        F.col("store_id").alias("store_id"),
        F.col("txn_year").alias("txn_year"),
        F.col("txn_month").alias("txn_month"),
        F.col("store_name").alias("store_name"),
        F.col("region").alias("region"),
        F.col("txn_count").alias("txn_count"),
        F.col("total_net_amount").alias("total_net_amount")
    )

    # Output Rejected Sales
    rejected_sales_df = invalid_sales_df.select(
        F.col("txn_id").alias("txn_id"),
        F.col("store_id").alias("store_id"),
        F.col("customer_id").alias("customer_id"),
        F.col("product_id").alias("product_id"),
        F.col("txn_date").alias("txn_date"),
        F.col("quantity").alias("quantity"),
        F.col("unit_price").alias("unit_price"),
        F.col("discount_pct").alias("discount_pct"),
        F.col("channel").alias("channel")
    )

    return {
        "Output_Customer_Product_Margin": customer_product_margin_df,
        "Output_Store_Monthly_Sales": store_monthly_sales_df,
        "Output_Rejected_Sales": rejected_sales_df
    }
