"""Deterministically rendered regression tests."""
from datetime import date, datetime
from decimal import Decimal

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (BooleanType, DateType, DecimalType, DoubleType, IntegerType, LongType, StringType, StructField, StructType, TimestampType)
from transform import transform

@pytest.fixture(scope="session")
def spark():
    # Small-data test settings: the default 200 shuffle partitions turn every
    # join/aggregation into 200 local tasks and exceed the test timeout.
    session = (SparkSession.builder.master("local[1]").appName("neuflow-unit-test")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.default.parallelism", "1")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate())
    yield session
    session.stop()

def test_001_scenario_1_valid_sales_transaction(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('store_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('product_id', DecimalType(18, 0), False), StructField('txn_date', DateType(), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False), StructField('discount_pct', DecimalType(5, 2), False), StructField('channel', StringType(), False)])
    rows_input_sales = [(Decimal('1'), Decimal('101'), Decimal('1001'), Decimal('2001'), date.fromisoformat('2023-01-15'), Decimal('10'), Decimal('20.00'), Decimal('5.00'), 'online')]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('1001'), 'John Doe', 'Retail', 'USA')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    schema_input_products = StructType([StructField('product_id', DecimalType(18, 0), False), StructField('product_name', StringType(), False), StructField('category', StringType(), False), StructField('cost_price', DecimalType(18, 2), False)])
    rows_input_products = [(Decimal('2001'), 'Widget', 'Gadgets', Decimal('15.00'))]
    inputs['Input_Products'] = spark.createDataFrame(rows_input_products, schema_input_products)
    schema_input_stores = StructType([StructField('store_id', DecimalType(18, 0), False), StructField('store_name', StringType(), False), StructField('region', StringType(), False)])
    rows_input_stores = [(Decimal('101'), 'Main Street', 'North')]
    inputs['Input_Stores'] = spark.createDataFrame(rows_input_stores, schema_input_stores)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Product_Margin', 'Output_Store_Monthly_Sales', 'Output_Rejected_Sales'])
    actual = actual['Output_Customer_Product_Margin']
    deterministic_columns = ['customer_id', 'product_id', 'category', 'segment', 'total_quantity', 'total_net_amount', 'total_margin']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'product_id']).collect()]
    expected_rows = [(Decimal('1001'), Decimal('2001'), 'Gadgets', 'Retail', Decimal('10'), Decimal('190.00'), Decimal('40.00'))]
    assert actual_rows == expected_rows

def test_002_scenario_2_invalid_sales_transaction(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('store_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('product_id', DecimalType(18, 0), False), StructField('txn_date', DateType(), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False), StructField('discount_pct', DecimalType(5, 2), False), StructField('channel', StringType(), False)])
    rows_input_sales = [(Decimal('2'), Decimal('102'), Decimal('1002'), Decimal('2002'), date.fromisoformat('2023-01-16'), Decimal('0'), Decimal('0.00'), Decimal('10.00'), 'offline')]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('1002'), 'Jane Smith', 'Wholesale', 'Canada')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    schema_input_products = StructType([StructField('product_id', DecimalType(18, 0), False), StructField('product_name', StringType(), False), StructField('category', StringType(), False), StructField('cost_price', DecimalType(18, 2), False)])
    rows_input_products = [(Decimal('2002'), 'Gizmo', 'Tools', Decimal('25.00'))]
    inputs['Input_Products'] = spark.createDataFrame(rows_input_products, schema_input_products)
    schema_input_stores = StructType([StructField('store_id', DecimalType(18, 0), False), StructField('store_name', StringType(), False), StructField('region', StringType(), False)])
    rows_input_stores = [(Decimal('102'), 'Market Square', 'South')]
    inputs['Input_Stores'] = spark.createDataFrame(rows_input_stores, schema_input_stores)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Product_Margin', 'Output_Store_Monthly_Sales', 'Output_Rejected_Sales'])
    actual = actual['Output_Rejected_Sales']
    deterministic_columns = ['txn_id', 'store_id', 'customer_id', 'product_id', 'txn_date', 'quantity', 'unit_price', 'discount_pct', 'channel']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['txn_id']).collect()]
    expected_rows = [(Decimal('2'), Decimal('102'), Decimal('1002'), Decimal('2002'), date.fromisoformat('2023-01-16'), Decimal('0'), Decimal('0.00'), Decimal('10.00'), 'offline')]
    assert actual_rows == expected_rows

def test_003_scenario_3_store_monthly_sales_aggregation(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('store_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('product_id', DecimalType(18, 0), False), StructField('txn_date', DateType(), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False), StructField('discount_pct', DecimalType(5, 2), False), StructField('channel', StringType(), False)])
    rows_input_sales = [(Decimal('3'), Decimal('101'), Decimal('1001'), Decimal('2001'), date.fromisoformat('2023-01-15'), Decimal('5'), Decimal('20.00'), Decimal('5.00'), 'online')]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('1001'), 'John Doe', 'Retail', 'USA')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    schema_input_products = StructType([StructField('product_id', DecimalType(18, 0), False), StructField('product_name', StringType(), False), StructField('category', StringType(), False), StructField('cost_price', DecimalType(18, 2), False)])
    rows_input_products = [(Decimal('2001'), 'Widget', 'Gadgets', Decimal('15.00'))]
    inputs['Input_Products'] = spark.createDataFrame(rows_input_products, schema_input_products)
    schema_input_stores = StructType([StructField('store_id', DecimalType(18, 0), False), StructField('store_name', StringType(), False), StructField('region', StringType(), False)])
    rows_input_stores = [(Decimal('101'), 'Main Street', 'North')]
    inputs['Input_Stores'] = spark.createDataFrame(rows_input_stores, schema_input_stores)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Product_Margin', 'Output_Store_Monthly_Sales', 'Output_Rejected_Sales'])
    actual = actual['Output_Store_Monthly_Sales']
    deterministic_columns = ['store_id', 'txn_year', 'txn_month', 'store_name', 'region', 'txn_count', 'total_net_amount']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['store_id', 'txn_year', 'txn_month']).collect()]
    expected_rows = [(Decimal('101'), Decimal('2023'), Decimal('1'), 'Main Street', 'North', Decimal('1'), Decimal('95.00'))]
    assert actual_rows == expected_rows
