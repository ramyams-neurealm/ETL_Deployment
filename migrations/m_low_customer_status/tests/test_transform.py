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

def test_001_scenario_1_happy_path_with_complete_data(spark):
    inputs = {}
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('STATUS', StringType(), True)])
    rows_src_customer = [(1, 'John Doe', 'Active'), (2, 'Jane Smith', 'Inactive')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_STATUS'])
    actual = actual['TGT_CUSTOMER_STATUS']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'STATUS']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID']).collect()]
    expected_rows = [(1, 'John Doe', 'Active'), (2, 'Jane Smith', 'Inactive')]
    assert actual_rows == expected_rows

def test_002_scenario_2_null_handling_for_customer_name_and_status(spark):
    inputs = {}
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('STATUS', StringType(), True)])
    rows_src_customer = [(3, None, None)]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_STATUS'])
    actual = actual['TGT_CUSTOMER_STATUS']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'STATUS']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID']).collect()]
    expected_rows = [(3, None, None)]
    assert actual_rows == expected_rows

def test_003_scenario_3_boundary_test_with_maximum_customer_id(spark):
    inputs = {}
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('STATUS', StringType(), True)])
    rows_src_customer = [(2147483647, 'Max ID', 'Active')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_STATUS'])
    actual = actual['TGT_CUSTOMER_STATUS']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'STATUS']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID']).collect()]
    expected_rows = [(2147483647, 'Max ID', 'Active')]
    assert actual_rows == expected_rows

def test_004_scenario_4_negative_test_with_invalid_customer_id(spark):
    inputs = {}
    schema_src_customer = StructType([StructField('CUSTOMER_ID', IntegerType(), False), StructField('CUSTOMER_NAME', StringType(), True), StructField('STATUS', StringType(), True)])
    rows_src_customer = [(-1, 'Invalid ID', 'Inactive')]
    inputs['SRC_CUSTOMER'] = spark.createDataFrame(rows_src_customer, schema_src_customer)
    actual = transform(inputs)
    assert isinstance(actual, dict)
    assert set(actual) == set(['TGT_CUSTOMER_STATUS'])
    actual = actual['TGT_CUSTOMER_STATUS']
    deterministic_columns = ['CUSTOMER_ID', 'CUSTOMER_NAME', 'STATUS']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['CUSTOMER_ID']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows
