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
    session = (SparkSession.builder.master("local[1]").appName("neuflow-unit-test").getOrCreate())
    yield session
    session.stop()

def test_001_scenario_1_happy_path_with_complete_orders(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('1'), Decimal('101'), date.fromisoformat('2023-01-15'), 'COMPLETE', Decimal('150.00')), (Decimal('2'), Decimal('102'), date.fromisoformat('2023-02-20'), 'COMPLETE', Decimal('200.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('101'), 'Alice', 'USA'), (Decimal('102'), 'Bob', 'Canada')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = [(Decimal('101'), Decimal('2023'), 'Alice', 'USA', Decimal('1'), Decimal('150.00'), Decimal('27.00')), (Decimal('102'), Decimal('2023'), 'Bob', 'Canada', Decimal('1'), Decimal('200.00'), Decimal('36.00'))]
    assert actual_rows == expected_rows

def test_002_scenario_2_filter_orders_below_minimum_amount(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('3'), Decimal('103'), date.fromisoformat('2023-03-10'), 'COMPLETE', Decimal('50.00')), (Decimal('4'), Decimal('104'), date.fromisoformat('2023-04-25'), 'COMPLETE', Decimal('75.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('103'), 'Charlie', 'UK'), (Decimal('104'), 'David', 'Germany')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows

def test_003_scenario_3_null_handling_for_order_status(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('5'), Decimal('105'), date.fromisoformat('2023-05-15'), 'PENDING', Decimal('120.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('105'), 'Eve', 'France')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = []
    assert actual_rows == expected_rows

def test_004_scenario_4_boundary_test_for_order_amount_equal_to_minimum(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('6'), Decimal('106'), date.fromisoformat('2023-06-30'), 'COMPLETE', Decimal('100.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('106'), 'Frank', 'Italy')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = [(Decimal('106'), Decimal('2023'), 'Frank', 'Italy', Decimal('1'), Decimal('100.00'), Decimal('18.00'))]
    assert actual_rows == expected_rows
