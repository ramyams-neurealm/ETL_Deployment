"""Deterministically rendered regression tests."""
from datetime import date, datetime
from decimal import Decimal

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (BooleanType, DateType, DecimalType, DoubleType, IntegerType, LongType, StringType, StructField, StructType, TimestampType)
from orders_customer_summary import transform

@pytest.fixture(scope="session")
def spark():
    session = (SparkSession.builder.master("local[1]").appName("neuflow-unit-test").getOrCreate())
    yield session
    session.stop()

def test_001_scenario_1_happy_path_with_complete_orders_and_valid_amounts(spark):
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

def test_002_scenario_2_filter_orders_with_status_not_complete(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('3'), Decimal('103'), date.fromisoformat('2023-03-10'), 'PENDING', Decimal('250.00')), (Decimal('4'), Decimal('104'), date.fromisoformat('2023-04-15'), 'COMPLETE', Decimal('300.00'))]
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
    expected_rows = [(Decimal('104'), Decimal('2023'), 'David', 'Germany', Decimal('1'), Decimal('300.00'), Decimal('54.00'))]
    assert actual_rows == expected_rows

def test_003_scenario_3_filter_orders_with_amount_below_min_order_amount(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('5'), Decimal('105'), date.fromisoformat('2023-05-05'), 'COMPLETE', Decimal('50.00')), (Decimal('6'), Decimal('106'), date.fromisoformat('2023-06-10'), 'COMPLETE', Decimal('120.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('105'), 'Eve', 'France'), (Decimal('106'), 'Frank', 'Italy')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = [(Decimal('106'), Decimal('2023'), 'Frank', 'Italy', Decimal('1'), Decimal('120.00'), Decimal('21.60'))]
    assert actual_rows == expected_rows

def test_004_scenario_4_join_orders_with_customers(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('7'), Decimal('107'), date.fromisoformat('2023-07-20'), 'COMPLETE', Decimal('180.00')), (Decimal('8'), Decimal('108'), date.fromisoformat('2023-08-25'), 'COMPLETE', Decimal('220.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('107'), 'Grace', 'Spain'), (Decimal('108'), 'Hank', 'Portugal')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = [(Decimal('107'), Decimal('2023'), 'Grace', 'Spain', Decimal('1'), Decimal('180.00'), Decimal('32.40')), (Decimal('108'), Decimal('2023'), 'Hank', 'Portugal', Decimal('1'), Decimal('220.00'), Decimal('39.60'))]
    assert actual_rows == expected_rows

def test_005_scenario_5_boundary_case_with_exact_min_order_amount(spark):
    inputs = {}
    schema_input_orders = StructType([StructField('order_id', DecimalType(18, 0), False), StructField('customer_id', DecimalType(18, 0), False), StructField('order_date', DateType(), False), StructField('status', StringType(), False), StructField('order_amount', DecimalType(18, 2), False)])
    rows_input_orders = [(Decimal('9'), Decimal('109'), date.fromisoformat('2023-09-15'), 'COMPLETE', Decimal('100.00'))]
    inputs['Input_Orders'] = spark.createDataFrame(rows_input_orders, schema_input_orders)
    schema_input_customers = StructType([StructField('customer_id', DecimalType(18, 0), False), StructField('customer_name', StringType(), False), StructField('country', StringType(), False)])
    rows_input_customers = [(Decimal('109'), 'Ivy', 'Netherlands')]
    inputs['Input_Customers'] = spark.createDataFrame(rows_input_customers, schema_input_customers)
    actual = transform(inputs, parameters={'MIN_ORDER_AMOUNT': '100'})
    assert isinstance(actual, dict)
    assert set(actual) == set(['Output_Customer_Year_Summary'])
    actual = actual['Output_Customer_Year_Summary']
    deterministic_columns = ['customer_id', 'order_year', 'customer_name', 'country', 'order_count', 'total_amount', 'total_tax']
    actual_rows = [tuple(row[c] for c in deterministic_columns) for row in actual.select(*deterministic_columns).orderBy(*['customer_id', 'order_year']).collect()]
    expected_rows = [(Decimal('109'), Decimal('2023'), 'Ivy', 'Netherlands', Decimal('1'), Decimal('100.00'), Decimal('18.00'))]
    assert actual_rows == expected_rows
