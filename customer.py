import pandas as pd
import numpy as np

df = pd.read_csv("customer_sales_dataset.csv")

df["Date_of_purchase"] = pd.to_datetime(df["Date_of_purchase"])
df["Month"] = df["Date_of_purchase"].dt.to_period("M")

today = df["Date_of_purchase"].max() + pd.Timedelta(days=1)
rfm = (
    df.groupby("Customer ID")
    .agg({
        "Date_of_purchase": lambda x: (today - x.max()).days,
        "Invoice Number": "count",
        "Total Amount": "sum"
    })
    .reset_index()
)

rfm.columns = ["Customer ID", "Recency", "Frequency", "Monetary"]
rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1]).astype(int)
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5]).astype(int)
rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]

def segment_customer(score):
    if score >= 12:
        return "Good Customer (Will Visit Next Month)"
    elif score <= 7:
        return "At Risk"
    else:
        return "Average"

rfm["Customer_Status"] = rfm["RFM_Score"].apply(segment_customer)

good_customers = rfm[rfm["Customer_Status"] == "Good Customer (Will Visit Next Month)"]
at_risk_customers = rfm[rfm["Customer_Status"] == "At Risk"]

monthly_sales = (
    df.groupby(["Month", "Product"])
    .agg({"Quantity_piece": "sum", "Total Amount": "sum"})
    .reset_index()
)

monthly_sales["Prev_Month_Sales"] = monthly_sales.groupby("Product")["Total Amount"].shift(1)
monthly_sales["Growth_Rate_%"] = ((monthly_sales["Total Amount"] - monthly_sales["Prev_Month_Sales"]) / monthly_sales["Prev_Month_Sales"]) * 10
monthly_sales["Growth_Rate_%"].fillna(0, inplace=True)

growth_summary = (
    monthly_sales.groupby("Product")["Growth_Rate_%"]
    .mean()
    .reset_index()
    .sort_values(by="Growth_Rate_%", ascending=False)
)

best_selling_products = growth_summary.head(5)

print("=== GOOD CUSTOMERS (Likely to Visit Next Month) ===")
print(good_customers[["Customer ID", "RFM_Score", "Customer_Status"]].head(), "\n")

print("=== AT RISK CUSTOMERS ===")
print(at_risk_customers[["Customer ID", "RFM_Score", "Customer_Status"]].head(), "\n")

print("=== BEST SELLING PRODUCTS (Predicted for Next Month) ===")
print(best_selling_products)

good_customers.to_csv("good_customers.csv", index=False)
at_risk_customers.to_csv("at_risk_customers.csv", index=False)
best_selling_products.to_csv("best_selling_products.csv", index=False)
