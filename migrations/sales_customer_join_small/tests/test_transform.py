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

def test_001_scenario_1_happy_path_with_valid_sales_and_customer_data(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False)])
    rows_input_sales = [(Decimal('1'), Decimal('1001'), Decimal('10'), Decimal('20.00')), (Decimal('2'), Decimal('1002'), Decimal('5'), Decimal('15.50'))]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False)])
    rows_input_customers = [(Decimal('1001'), 'John Doe', 'Retail'), (Decimal('1002'), 'Jane Smith', 'Wholesale')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Sales_Customer'])
    actual = actual['Output_Sales_Customer']
    deterministic_columns = ['txn_id', 'customer_id', 'quantity', 'unit_price', 'customer_name', 'segment']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['txn_id', 'customer_id']).collect()]
    expected_rows = [(Decimal('1'), Decimal('1001'), Decimal('10'), Decimal('20.00'), 'John Doe', 'Retail'), (Decimal('2'), Decimal('1002'), Decimal('5'), Decimal('15.50'), 'Jane Smith', 'Wholesale')]
    assert actual_rows == expected_rows

def test_002_scenario_2_boundary_case_with_minimum_quantity(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False)])
    rows_input_sales = [(Decimal('3'), Decimal('1003'), Decimal('1'), Decimal('10.00'))]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False)])
    rows_input_customers = [(Decimal('1003'), 'Alice Brown', 'Corporate')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Sales_Customer'])
    actual = actual['Output_Sales_Customer']
    deterministic_columns = ['txn_id', 'customer_id', 'quantity', 'unit_price', 'customer_name', 'segment']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['txn_id', 'customer_id']).collect()]
    expected_rows = [(Decimal('3'), Decimal('1003'), Decimal('1'), Decimal('10.00'), 'Alice Brown', 'Corporate')]
    assert actual_rows == expected_rows

def test_003_scenario_3_null_handling_with_missing_customer_data(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False)])
    rows_input_sales = [(Decimal('4'), Decimal('1004'), Decimal('3'), Decimal('30.00'))]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False)])
    rows_input_customers = [(Decimal('1005'), 'Charlie Green', 'Enterprise')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Sales_Customer'])
    actual = actual['Output_Sales_Customer']
    deterministic_columns = ['txn_id', 'customer_id', 'quantity', 'unit_price', 'customer_name', 'segment']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['txn_id', 'customer_id']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows

def test_004_scenario_4_negative_case_with_no_matching_customer(spark):
    inputs = {}
    schema_input_sales = StructType([StructField('txn_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('quantity', DecimalType(9, 0), False), StructField('unit_price', DecimalType(18, 2), False)])
    rows_input_sales = [(Decimal('5'), Decimal('9999'), Decimal('2'), Decimal('50.00'))]
    inputs['Input_Sales'] = spark.createDataFrame(rows_input_sales, schema_input_sales)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('segment', StringType(), False)])
    rows_input_customers = [(Decimal('1006'), 'David White', 'SMB')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'AI_DB': '/opt/abinitio/db', 'AI_SERIAL': '/data/serial', 'MIN_QTY': '1'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Sales_Customer'])
    actual = actual['Output_Sales_Customer']
    deterministic_columns = ['txn_id', 'customer_id', 'quantity', 'unit_price', 'customer_name', 'segment']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['txn_id', 'customer_id']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows
