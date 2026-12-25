import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 
df = pd.read_csv("fintech_dataset_5000.csv")

# 01 - Data Understanding
# Check dataset dimensions
print("Dataset shape:", df.shape)

# Check column names
print("\nColumn names:")
print(df.columns.tolist())

# Display first 5 rows
df.head()

# Check data types
df.info()

# Covert data types
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Check missing values
missing_values = df.isnull().sum()
print(missing_values)
print("\nTotal missing values:",
      missing_values.sum())

# Duplicate rows
duplicated_rows = df.duplicated().sum()
print("Duplicated rows:", duplicated_rows)

# Categorical variables
categorical_columns = [
    "transaction_type",
    "category",
    "currency",
    "device_type",
    "transaction_status",
    "kyc_level",
    "risk_level",
    "is_fraud"
]

for col in categorical_columns:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())

# Numerical variables
df.describe()

# All variables
df.describe(include="all")

# 02 - Business Understanding
# Transaction time coverage: What is the time period covered by the dataset?
print("Start date:", df["timestamp"].min())
print("End date:", df["timestamp"].max())

# Customer distribution: How many unique customers are represented in the dataset?
print("Total customers:", df["customer_id"].nunique())
print("Total transactions:", df["transaction_id"].nunique())

customer_frequency = (
    df["customer_id"].value_counts()
)

print(customer_frequency)

print("Descriptive statistics:", 
      customer_frequency.describe())

repeat_customers = customer_frequency[customer_frequency > 1]

print("Customers with more than one transaction:", repeat_customers)

# Transaction status distribution: What is the distribution of transaction outcomes?
status_distribution = df["transaction_status"].value_counts()
print(status_distribution)

print("\nPercentage")
print (df["transaction_status"].value_counts(normalize = True) * 100)

# Currency distribution: Which currencies are represented in the dataset?
currency = df["currency"].value_counts()
print(currency)

# Transactions across different currencies
currency_summary = (
    df.groupby("currency")["amount"]
    .sum()
    .rename("total_amount_by_currency")
)

print(currency_summary)

# Fraud distribution: What proportion of transactions are flagged as fraudulent?
fraud = df["is_fraud"].value_counts()
print(fraud)

print("\nPercentage")
print (df["is_fraud"].value_counts(normalize = True) * 100)

# Summary Table
total_customers = df["customer_id"].nunique()

repeat_customer_count = len(repeat_customers)

repeat_customer_rate = (
    repeat_customer_count / total_customers * 100
)

single_transaction_count = (
    customer_frequency == 1
).sum()

print("Total unique customers:", total_customers)
print("Repeat customers:", repeat_customer_count)
print("Single-transaction customers:", single_transaction_count)

print("Repeat customer rate:",
      round(repeat_customer_rate, 2), "%")

# 03 - Fraud transactions by type
fraud_df = df[df["is_fraud"] == True]

# Analyze fraud by different dimensions
fraud_device_type = fraud_df["device_type"].value_counts()
fraud_transaction_type = fraud_df["transaction_type"].value_counts()
fraud_bank_name = fraud_df["bank_name"].value_counts()
fraud_timestamp = fraud_df["timestamp"].value_counts()

print("Fraud by device type:", fraud_device_type)
print("Fraud by transaction type:", fraud_transaction_type)
print("Fraud by bank name", fraud_bank_name)
print("Fraud by timestamp:", fraud_timestamp)

# Fraud rate by device type
fraud_value_by_device = (
    df[df["is_fraud"] == True]
    .groupby("device_type")["amount"]
    .agg(["count", "mean", "sum"])
)

fraud_value_by_device.columns = [
    "fraud_count",
    "average_fraud_transaction_amount",
    "total_fraud_transaction_amount"
]

print(fraud_value_by_device.round(2))

# Fraud rate by transaction type
# Which transaction type is associated with high fraud rate?
fraud_by_transaction = (
    df.groupby("transaction_type")["is_fraud"]
    .agg(["sum", "count", "mean"])
)

fraud_by_transaction.columns = [
    "fraud_count", "total_transactions", "fraud_rate"
]

fraud_by_transaction["fraud_rate"] *= 100

print(fraud_by_transaction.round(2))

# Fraud rate by bank name
# Is there a difference in fraud rate between banks?
fraud_by_bank = (
    df.groupby("bank_name")["is_fraud"]
    .agg(["sum", "count", "mean"])
)

fraud_by_bank.columns = [
    "fraud_count", "total_transactions", "fraud_rate"
]

fraud_by_bank["fraud_rate"] *= 100

fraud_by_bank_sorted = (
    fraud_by_bank
    .sort_values("fraud_rate", ascending=False)
)

print(fraud_by_bank_sorted.round(2))

# Fraud rate by risk level
# Do 'High Risk' transactions actually observe higher fraud rate?
fraud_by_risk = (
    df.groupby("risk_level")["is_fraud"]
    .agg(["sum", "count", "mean"])
)

fraud_by_risk.columns = [
    "fraud_count", "total_transactions", "fraud_rate"
]

fraud_by_risk["fraud_rate"] *= 100

print(fraud_by_risk.round(2))

# Multidimension fraud analysis
fraud_by_device_risk = (
    df.groupby(["device_type", "risk_level"])["is_fraud"]
    .agg(["sum", "count", "mean"])
)

fraud_by_device_risk.columns = [
    "fraud_count", "total_transactions", "fraud_rate"
]

fraud_by_device_risk["fraud_rate"] *= 100

print(fraud_by_device_risk.round(2))


# Define transaction amount ranges
bins = [0, 1000, 5000, 10000, 50000, float("inf")]

labels = [
    "0-1K",
    "1K-5K",
    "5K-10K",
    "10K-50K",
    "Above 50K"
]

# Categorize transaction amounts
df["amount_range"] = pd.cut(
    df["amount"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# Analyze fraud by currency and amount range
fraud_by_currency_amount = (
    df.groupby(["currency", "amount_range"], observed=True)["is_fraud"]
    .agg(["sum", "count", "mean"])
)

# Rename columns
fraud_by_currency_amount.columns = [
    "fraud_count",
    "total_transactions",
    "fraud_rate"
]

# Convert fraud rate to percentage
fraud_by_currency_amount["fraud_rate"] *= 100

print(fraud_by_currency_amount.round(2))

# 04 - Visualization: Fraud Rate by Amount Range & Currency
# Get all currencies
fraud_by_currency_amount = (
    df.groupby(["currency", "amount_range"], observed=True)["is_fraud"]
    .mean()
    .mul(100)
    .reset_index(name="fraud_rate")
)
currencies = fraud_by_currency_amount["currency"].unique()

# Fraud analysis with transaction volume and fraud rate
fraud_analysis = (
    df.groupby(["currency", "amount_range"], observed=True)
    ["is_fraud"]
    .agg(["sum", "count", "mean"])
    .reset_index()
)

fraud_analysis.columns = [
    "currency",
    "amount_range",
    "fraud_count",
    "total_transactions",
    "fraud_rate"
]

fraud_analysis["fraud_rate"] *= 100

print(fraud_analysis.round(2))

# Create separate charts for each currency
for currency in fraud_analysis["currency"].unique():

    currency_data = fraud_analysis[
        fraud_analysis["currency"] == currency
    ]

    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.bar(
        currency_data["amount_range"].astype(str),
        currency_data["total_transactions"],
        alpha=0.6,
        label="Transaction Volume"
    )

    ax1.set_xlabel("Transaction Amount Range")
    ax1.set_ylabel("Total Transactions")

    ax2 = ax1.twinx()

    ax2.plot(
        currency_data["amount_range"].astype(str),
        currency_data["fraud_rate"],
        marker="o",
        label="Fraud Rate"
    )

    ax2.set_ylabel("Fraud Rate (%)")

    plt.title(f"Fraud Rate and Transaction Volume - {currency}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()







      











