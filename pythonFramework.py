import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# SAMPLE DATA
# -----------------------------

data = {
    "design": [8, 7, 9, 6, 5],
    "material": [7, 8, 9, 6, 5],
    "functionality": [9, 7, 8, 6, 5],
    "customization": [6, 8, 7, 5, 4],
    "price": [15, 18, 20, 12, 10],
    "demand": [120, 100, 90, 140, 160]
}

df = pd.DataFrame(data)

# -----------------------------
# MODEL PARAMETERS
# (temporary estimates)
# -----------------------------

a = 2.0   # design weight
b = 1.5   # material weight
c = 2.5   # functionality weight
d = 1.0   # customization weight

e = 50    # baseline demand
g = 4     # price sensitivity

production_cost = 500

# -----------------------------
# MODEL 1: PREFERENCE SCORE
# -----------------------------

df["preference_score"] = (
    a * df["design"] +
    b * df["material"] +
    c * df["functionality"] +
    d * df["customization"]
)

# -----------------------------
# MODEL 2: DEMAND MODEL
# -----------------------------

df["predicted_demand"] = (
    e +
    a * df["design"] +
    b * df["material"] +
    c * df["functionality"] +
    d * df["customization"]
    - g * df["price"]
)

# -----------------------------
# MODEL 3: PROFIT MODEL
# -----------------------------

df["profit"] = (
    df["price"] * df["predicted_demand"]
    - production_cost
)

# -----------------------------
# FIND OPTIMAL PRICE
# -----------------------------

prices = np.arange(5, 31, 1)

profits = []

avg_design = df["design"].mean()
avg_material = df["material"].mean()
avg_functionality = df["functionality"].mean()
avg_customization = df["customization"].mean()

for P in prices:

    Q = (
        e +
        a * avg_design +
        b * avg_material +
        c * avg_functionality +
        d * avg_customization
        - g * P
    )

    profit = P * Q - production_cost

    profits.append(profit)

optimal_index = np.argmax(profits)

optimal_price = prices[optimal_index]
max_profit = profits[optimal_index]

print("Optimal Price:", optimal_price)
print("Maximum Profit:", round(max_profit, 2))

# -----------------------------
# SENSITIVITY ANALYSIS
# -----------------------------

# What if price increases by 10%?

df["price_plus_10pct"] = df["price"] * 1.10

df["new_demand"] = (
    e +
    a * df["design"] +
    b * df["material"] +
    c * df["functionality"] +
    d * df["customization"]
    - g * df["price_plus_10pct"]
)

# What if production cost rises?

higher_cost = production_cost * 1.20

df["profit_higher_cost"] = (
    df["price"] * df["predicted_demand"]
    - higher_cost
)

# -----------------------------
# DISPLAY RESULTS
# -----------------------------

print(df)

# -----------------------------
# PLOT PROFIT CURVE
# -----------------------------

plt.plot(prices, profits)

plt.xlabel("Price")
plt.ylabel("Profit")
plt.title("Profit vs Price")

plt.show()
