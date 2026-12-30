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

def test_001_scenario_1_happy_path_completed_orders_with_active_customers(spark):
    inputs = {}
    schema_src_order = StructType([StructField('ORDER_ID', IntegerType(), False), StructField('CUSTOMER_ID', IntegerType(), False), StructField('ORDER_DATE', TimestampType(), True), StructField('QUANTITY', IntegerType(), True), StructField('UNIT_PRICE', DecimalType(12, 2), True), StructField('ORDER_STATUS', StringType(), True)])
    rows_src_order = [(1, 101, datetime.fromisoformat('2023-01-15T00:00:00'), 10, Decimal('20.00'), 'COMPLETED'), (2, 102, datetime.fromisoformat('2023-01-20T00:00:00'), 5, Decimal('15.00'), 'COMPLETED')]
    inputs['SRC_ORDER'] = spark.createDataFrame(rows_src_order, schema_src_order)
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('REGION', StringType(), True), StructField('ACTIVE_FLAG', StringType(), True)])
    rows_src_customer = [(101, 'Alice', 'North', 'Y'), (102, 'Bob', 'South', 'Y')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_MONTHLY_SALES'])
    actual = actual['TGT_CUSTOMER_MONTHLY_SALES']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'REGION', 'SALES_MONTH', 'TOTAL_NET_SALES']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID', 'SALES_MONTH']).collect()]
    expected_rows = [(101, 'Alice', 'North', datetime.fromisoformat('2023-01-01T00:00:00'), Decimal('200.00')), (102, 'Bob', 'South', datetime.fromisoformat('2023-01-01T00:00:00'), Decimal('75.00'))]
    assert actual_rows == expected_rows

def test_002_scenario_2_filter_inactive_customers(spark):
    inputs = {}
    schema_src_order = StructType([StructField('ORDER_ID', IntegerType(), False), StructField('CUSTOMER_ID', IntegerType(), False), StructField('ORDER_DATE', TimestampType(), True), StructField('QUANTITY', IntegerType(), True), StructField('UNIT_PRICE', DecimalType(12, 2), True), StructField('ORDER_STATUS', StringType(), True)])
    rows_src_order = [(3, 103, datetime.fromisoformat('2023-02-10T00:00:00'), 8, Decimal('30.00'), 'COMPLETED')]
    inputs['SRC_ORDER'] = spark.createDataFrame(rows_src_order, schema_src_order)
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('REGION', StringType(), True), StructField('ACTIVE_FLAG', StringType(), True)])
    rows_src_customer = [(103, 'Charlie', 'East', 'N')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_MONTHLY_SALES'])
    actual = actual['TGT_CUSTOMER_MONTHLY_SALES']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'REGION', 'SALES_MONTH', 'TOTAL_NET_SALES']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID', 'SALES_MONTH']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows

def test_003_scenario_3_filter_non_completed_orders(spark):
    inputs = {}
    schema_src_order = StructType([StructField('ORDER_ID', IntegerType(), False), StructField('CUSTOMER_ID', IntegerType(), False), StructField('ORDER_DATE', TimestampType(), True), StructField('QUANTITY', IntegerType(), True), StructField('UNIT_PRICE', DecimalType(12, 2), True), StructField('ORDER_STATUS', StringType(), True)])
    rows_src_order = [(4, 104, datetime.fromisoformat('2023-03-05T00:00:00'), 12, Decimal('25.00'), 'PENDING')]
    inputs['SRC_ORDER'] = spark.createDataFrame(rows_src_order, schema_src_order)
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('REGION', StringType(), True), StructField('ACTIVE_FLAG', StringType(), True)])
    rows_src_customer = [(104, 'David', 'West', 'Y')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_MONTHLY_SALES'])
    actual = actual['TGT_CUSTOMER_MONTHLY_SALES']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'REGION', 'SALES_MONTH', 'TOTAL_NET_SALES']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID', 'SALES_MONTH']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows

def test_004_scenario_4_boundary_null_order_date(spark):
    inputs = {}
    schema_src_order = StructType([StructField('ORDER_ID', IntegerType(), False), StructField('CUSTOMER_ID', IntegerType(), False), StructField('ORDER_DATE', TimestampType(), True), StructField('QUANTITY', IntegerType(), True), StructField('UNIT_PRICE', DecimalType(12, 2), True), StructField('ORDER_STATUS', StringType(), True)])
    rows_src_order = [(5, 105, None, 7, Decimal('40.00'), 'COMPLETED')]
    inputs['SRC_ORDER'] = spark.createDataFrame(rows_src_order, schema_src_order)
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('REGION', StringType(), True), StructField('ACTIVE_FLAG', StringType(), True)])
    rows_src_customer = [(105, 'Eve', 'Central', 'Y')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_MONTHLY_SALES'])
    actual = actual['TGT_CUSTOMER_MONTHLY_SALES']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'REGION', 'SALES_MONTH', 'TOTAL_NET_SALES']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID', 'SALES_MONTH']).collect()]
    expected_rows = [(105, 'Eve', 'Central', None, Decimal('280.00'))]
    assert actual_rows == expected_rows
