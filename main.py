import pandas as pd

# Load retail sales dataset
df = pd.read_csv("Dataset/train.csv")

# Display first 5 rows
print(df.head())

# Display dataset information
print(df.info())
print("Total Rows and Columns:", df.shape)
print("Column Names:", df.columns.tolist())
print("Missing Values:")
print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())
df["date"] = pd.to_datetime(df["date"])
print(df.dtypes)
print("Total Sales:", df["sales"].sum())

print("Average Sales:", df["sales"].mean())

print("Maximum Sales:", df["sales"].max())

print("Minimum Sales:", df["sales"].min())
product_sales = df.groupby("family")["sales"].sum()

print("Product Category Sales:")
print(product_sales)
print("Best Selling Category:")
print(product_sales.idxmax())

print("Lowest Selling Category:")
print(product_sales.idxmin())
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
product_sales.sort_values(ascending=False).plot(
    kind="bar",
    figsize=(14, 6),
    title="Product Category Sales Analysis"
)

plt.xlabel("Product Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()
# Monthly Sales Analysis

df["year_month"] = df["date"].dt.to_period("M")

monthly_sales = df.groupby("year_month")["sales"].sum()

print("Monthly Sales:")
print(monthly_sales)
monthly_sales.plot(
    kind="line",
    figsize=(12, 6),
    title="Monthly Sales Trend"
)

plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
store_sales = df.groupby("store_nbr")["sales"].sum()

print("Store-wise Sales:")
print(store_sales)

print("Highest Sales Store:")
print(store_sales.idxmax())

print("Lowest Sales Store:")
print(store_sales.idxmin())
store_sales.plot(
    kind="bar",
    figsize=(12, 6),
    title="Store-wise Sales Analysis"
)

plt.xlabel("Store Number")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.show()
promotion_sales = df.groupby("onpromotion")["sales"].mean()

print("Promotion-wise Average Sales:")
print(promotion_sales)
print(promotion_sales.head(10))
promotion_sales.head(20).plot(
    kind="bar",
    figsize=(12, 6),
    title="Promotion-wise Average Sales"
)

plt.xlabel("Number of Items on Promotion")
plt.ylabel("Average Sales")
plt.tight_layout()
plt.show()
oil_df = pd.read_csv("Dataset/oil.csv")

print("Oil Price Data:")
print(oil_df.head())

print("Oil Dataset Shape:", oil_df.shape)
print("Oil Missing Values:")
print(oil_df.isnull().sum())
oil_df["dcoilwtico"] = oil_df["dcoilwtico"].ffill()

print("Missing Values After Filling:")
print(oil_df.isnull().sum())
oil_df["dcoilwtico"] = oil_df["dcoilwtico"].bfill()

print("Final Missing Values:")
print(oil_df.isnull().sum())
print("Average Oil Price:", oil_df["dcoilwtico"].mean())
print("Maximum Oil Price:", oil_df["dcoilwtico"].max())
print("Minimum Oil Price:", oil_df["dcoilwtico"].min())
oil_df["date"] = pd.to_datetime(oil_df["date"])

oil_df.plot(
    x="date",
    y="dcoilwtico",
    kind="line",
    figsize=(12, 6),
    title="Daily Oil Price Trend"
)

plt.xlabel("Date")
plt.ylabel("Oil Price (USD per Barrel)")
plt.tight_layout()
plt.show()
merged_df = pd.merge(df, oil_df, on="date", how="left")

print("Merged Dataset:")
print(merged_df.head())

print("Merged Dataset Shape:", merged_df.shape)
correlation = merged_df["sales"].corr(merged_df["dcoilwtico"])

print("Oil Price and Sales Correlation:", correlation)
daily_sales = merged_df.groupby("date")["sales"].sum()

daily_oil = merged_df.groupby("date")["dcoilwtico"].first()

daily_analysis = pd.DataFrame({
    "sales": daily_sales,
    "oil_price": daily_oil
})

average_oil = daily_analysis["oil_price"].median()

daily_analysis["oil_category"] = daily_analysis["oil_price"].apply(
    lambda x: "High" if x >= average_oil else "Low"
)

print("Average Sales Based on Oil Price:")
print(daily_analysis.groupby("oil_category")["sales"].mean())
category_sales = merged_df.groupby("family")["sales"].sum()

print("Category-wise Sales:")
print(category_sales)

print("Highest Selling Category:", category_sales.idxmax())
print("Lowest Selling Category:", category_sales.idxmin())
forecast_df = monthly_sales.reset_index()

forecast_df.columns = ["Month", "Sales"]

print("Forecasting Dataset:")
print(forecast_df.head())

print("Total Months:", len(forecast_df))
train_data = forecast_df.iloc[:45]
test_data = forecast_df.iloc[45:]

train_x = train_data.index.values.reshape(-1, 1)
train_y = train_data["Sales"]

test_x = test_data.index.values.reshape(-1, 1)

model = LinearRegression()
model.fit(train_x, train_y)

predictions = model.predict(test_x)

print("Predicted Sales:")
print(predictions)
comparison = pd.DataFrame({
    "Month": test_data["Month"].astype(str).values,
    "Actual Sales": test_data["Sales"].values,
    "Predicted Sales": predictions
})

print("Actual vs Predicted Sales:")
print(comparison)
comparison.to_csv("Dashboard/actual_vs_predicted.csv", index=False)
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(
    test_data["Sales"],
    predictions
)

print("Mean Absolute Error:", mae)
mape = (
    abs((test_data["Sales"].values - predictions) /
    test_data["Sales"].values).mean()
) * 100

print("Mean Absolute Percentage Error:", mape)
plt.figure(figsize=(12, 6))

plt.plot(comparison["Month"], comparison["Actual Sales"],
         label="Actual Sales", marker="o")

plt.plot(comparison["Month"], comparison["Predicted Sales"],
         label="Predicted Sales", marker="o")

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Actual vs Predicted Sales")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(
    test_data["Sales"],
    predictions
)

print("Mean Absolute Error:", mae)
all_x = forecast_df.index.values.reshape(-1, 1)
all_y = forecast_df["Sales"]

model.fit(all_x, all_y)

future_x = [[56], [57], [58], [59], [60], [61]]

future_predictions = model.predict(future_x)

print("Future Sales Predictions:")
print(future_predictions)
future_months = [
    "2017-09", "2017-10", "2017-11",
    "2017-12", "2018-01", "2018-02"
]
future_forecast = pd.DataFrame({
    "Month": future_months,
    "Predicted Sales": future_predictions
})

future_forecast.to_csv("Dashboard/future_forecast.csv", index=False)

plt.figure(figsize=(10, 5))

plt.plot(
    future_months,
    future_predictions,
    marker="o"
)

plt.title("Future Sales Forecasting")
plt.xlabel("Future Months")
plt.ylabel("Predicted Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
inventory_df = pd.read_csv("Dataset/inventory.csv")

print("Inventory Data:")
print(inventory_df)
inventory_df["Status"] = inventory_df.apply(
    lambda row: "Low Stock"
    if row["Stock"] < row["Minimum_Stock"]
    else "Normal",
    axis=1
)

print("Inventory Stock Analysis:")
print(inventory_df)
inventory_df["Reorder_Quantity"] = (
    inventory_df["Minimum_Stock"] - inventory_df["Stock"]
).clip(lower=0)

print("Stock Reorder Analysis:")
print(inventory_df)
inventory_df.plot(
    x="Product",
    y=["Stock", "Minimum_Stock"],
    kind="bar",
    figsize=(10, 5),
    title="Inventory Stock Level Analysis"
)

plt.xlabel("Product")
plt.ylabel("Quantity")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
category_demand = df.groupby("family")["sales"].mean()

print("Average Sales by Product Category:")
print(category_demand)
category_mapping = {
    "Grocery": "GROCERY I",
    "Beverages": "BEVERAGES",
    "Dairy": "DAIRY",
    "Books": "BOOKS",
    "Cleaning": "CLEANING"
}

inventory_df["Sales_Category"] = inventory_df["Product"].map(category_mapping)

inventory_sales = pd.merge(
    inventory_df,
    category_demand,
    left_on="Sales_Category",
    right_index=True,
    how="left"
)

inventory_sales = inventory_sales.rename(
    columns={"sales": "Average_Daily_Sales"}
)

print("Sales and Inventory Integration:")
print(inventory_sales)
low_stock = inventory_sales[
    inventory_sales["Status"] == "Low Stock"
]

print("Low Stock Reorder Report:")
print(low_stock[[
    "Product",
    "Stock",
    "Minimum_Stock",
    "Reorder_Quantity"
]])
low_stock.plot(
    x="Product",
    y="Reorder_Quantity",
    kind="bar",
    color="orange",
    figsize=(8, 5),
    title="Inventory Reorder Quantity"
)

plt.xlabel("Product")
plt.ylabel("Reorder Quantity")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# 1. Monthly Sales Trend
monthly_sales.plot(ax=axes[0, 0], title="Monthly Sales Trend")
axes[0, 0].set_xlabel("Month")
axes[0, 0].set_ylabel("Sales")

# 2. Inventory Stock Analysis
inventory_df.plot(
    x="Product",
    y=["Stock", "Minimum_Stock"],
    kind="bar",
    ax=axes[0, 1],
    title="Inventory Stock Analysis"
)

# 3. Top 10 Category Sales
category_demand.nlargest(10).plot(
    kind="bar",
    ax=axes[1, 0],
    title="Top 10 Product Categories"
)
axes[1, 0].set_ylabel("Average Sales")

# 4. Reorder Quantity
low_stock.plot(
    x="Product",
    y="Reorder_Quantity",
    kind="bar",
    ax=axes[1, 1],
    title="Inventory Reorder Quantity"
)

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(3, 2, figsize=(16, 14))

# 1. Store-wise Sales
store_sales.plot(
    kind="bar",
    ax=axes[0, 0],
    title="Store-wise Sales Analysis"
)
axes[0, 0].set_ylabel("Total Sales")

# 2. Promotion Analysis
promotion_sales.plot(
    kind="bar",
    ax=axes[0, 1],
    title="Promotion-wise Average Sales"
)
axes[0, 1].set_ylabel("Average Sales")

# 3. Oil Price Trend
oil_df.plot(
    x="date",
    y="dcoilwtico",
    ax=axes[1, 0],
    title="Oil Price Trend",
    legend=False
)
axes[1, 0].set_ylabel("Oil Price")

# 4. Actual vs Predicted Sales
axes[1, 1].plot(
    test_data["Month"].astype(str),
    test_data["Sales"],
    label="Actual Sales"
)
axes[1, 1].plot(
    test_data["Month"].astype(str),
    predictions,
    label="Predicted Sales"
)
axes[1, 1].set_title("Actual vs Predicted Sales")
axes[1, 1].tick_params(axis="x", rotation=90)
axes[1, 1].legend()

# 5. Future Sales Forecast
axes[2, 0].plot(
    range(len(future_predictions)),
    future_predictions,
    marker="o"
)
axes[2, 0].set_title("Future Sales Forecast")
axes[2, 0].set_ylabel("Predicted Sales")

# Empty sixth position
axes[2, 1].axis("off")

plt.suptitle("SALES ANALYSIS AND FORECASTING DASHBOARD", fontsize=16)
plt.tight_layout()
plt.show()
plt.show()
# Export data for Power BI

monthly_sales.to_csv("Dashboard/monthly_sales.csv")

category_demand.to_csv("Dashboard/category_sales.csv")

store_sales.to_csv("Dashboard/store_sales.csv")

promotion_sales.to_csv("Dashboard/promotion_sales.csv")

inventory_sales.to_csv("Dashboard/inventory_sales.csv", index=False)

low_stock.to_csv("Dashboard/low_stock.csv", index=False)

test_data.to_csv("Dashboard/actual_sales.csv", index=False)

oil_df.to_csv("Dashboard/oil_data.csv", index=False)

