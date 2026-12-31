"""
Data Collection Module - Collects large datasets from business, healthcare, finance, and sales domains.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
import json


def download_sample_datasets(data_dir: str = "data"):
    """
    Download and create sample datasets from multiple domains.
    
    Creates realistic synthetic datasets for:
    - Business/Sales
    - Healthcare
    - Finance
    """
    
    data_path = Path(data_dir)
    (data_path / "raw").mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("TASK 1: Data Collection")
    print("=" * 60)
    
    # 1. Business/Sales Dataset
    print("\n[1/4] Generating Business/Sales Dataset...")
    business_data = pd.DataFrame({
        'transaction_id': range(1, 1001),
        'amount': np.round(np.random.uniform(10, 500, 1000), 2),
        'customer_id': np.random.randint(1, 1001, 1000),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Home'], 1000),
        'transaction_date': pd.date_range('2023-01-01', periods=1000, freq='H'),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 1000),
        'discount_applied': np.random.choice([True, False], 1000),
        'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'Cash', 'Transfer'], 1000),
    })
    business_data.to_csv(data_path / "raw" / "business_sales.csv", index=False)
    print(f"  ✓ Saved: {business_data.shape[0]} rows, {business_data.shape[1]} columns")
    
    # 2. Healthcare Dataset
    print("[2/4] Generating Healthcare Dataset...")
    healthcare_data = pd.DataFrame({
        'patient_id': range(1, 501),
        'age': np.random.randint(18, 80, 500),
        'gender': np.random.choice(['M', 'F'], 500),
        'blood_pressure': np.random.randint(90, 180, 500),
        'cholesterol_level': np.random.randint(150, 300, 500),
        'heart_rate': np.random.randint(60, 100, 500),
        'diagnosis': np.random.choice(['Normal', 'High BP', 'Diabetes', 'Healthy'], 500),
        'admission_date': pd.date_range('2023-01-01', periods=500, freq='D'),
    })
    healthcare_data.to_csv(data_path / "raw" / "healthcare_data.csv", index=False)
    print(f"  ✓ Saved: {healthcare_data.shape[0]} rows, {healthcare_data.shape[1]} columns")
    
    # 3. Finance Dataset (with fraud detection)
    print("[3/4] Generating Finance/Fraud Dataset...")
    finance_data = pd.DataFrame({
        'transaction_id': range(1, 1001),
        'amount': np.round(np.random.uniform(100, 50000, 1000), 2),
        'account_type': np.random.choice(['Savings', 'Checking', 'Investment'], 1000),
        'transaction_type': np.random.choice(['Deposit', 'Withdrawal', 'Transfer'], 1000),
        'customer_age': np.random.randint(18, 70, 1000),
        'risk_score': np.round(np.random.uniform(0, 1, 1000), 4),
        'is_fraud': np.random.choice([True, False], 1000, p=[0.95, 0.05]),
        'timestamp': pd.date_range('2023-01-01', periods=1000, freq='H'),
    })
    finance_data.to_csv(data_path / "raw" / "finance_data.csv", index=False)
    print(f"  ✓ Saved: {finance_data.shape[0]} rows, {finance_data.shape[1]} columns")
    
    # 4. Sales Dataset
    print("[4/4] Generating Sales Dataset...")
    sales_data = pd.DataFrame({
        'order_id': range(1, 1001),
        'quantity': np.random.randint(1, 20, 1000),
        'unit_price': np.round(np.random.uniform(5, 200, 1000), 2),
        'discount': np.round(np.random.uniform(0, 0.3, 1000), 2),
        'payment_method': np.random.choice(['Credit Card', 'Debit Card', 'Cash'], 1000),
        'shipping_cost': np.round(np.random.uniform(0, 50, 1000), 2),
        'customer_since': np.random.randint(1, 10, 1000),
        'order_date': pd.date_range('2023-01-01', periods=1000, freq='D'),
    })
    sales_data.to_csv(data_path / "raw" / "sales_data.csv", index=False)
    print(f"  ✓ Saved: {sales_data.shape[0]} rows, {sales_data.shape[1]} columns")
    
    print("\n" + "=" * 60)
    print("✓ Data Collection Complete!")
    print(f"   Total datasets: 4")
    print(f"   Total records: {1000 + 500 + 1000 + 1000}")
    print("=" * 60 + "\n")
    
    return {
        'business_sales': data_path / "raw" / "business_sales.csv",
        'healthcare_data': data_path / "raw" / "healthcare_data.csv",
        'finance_data': data_path / "raw" / "finance_data.csv",
        'sales_data': data_path / "raw" / "sales_data.csv"
    }


def list_datasets(data_dir: str = "data") -> list:
    """List all available datasets."""
    data_path = Path(data_dir) / "raw"
    if data_path.exists():
        return list(data_path.iterdir())
    return []


def load_dataset(filename: str, data_dir: str = "data") -> pd.DataFrame:
    """Load a specific dataset."""
    data_path = Path(data_dir) / "raw" / filename
    if data_path.exists():
        return pd.read_csv(data_path)
    raise FileNotFoundError(f"Dataset not found: {data_path}")