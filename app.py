
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(
    page_title="Retail Customer Insights",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Customer Segmentation & Association Mining Dashboard")
st.write("Analyze customer purchasing behavior and discover useful product associations.")

# Generate a sample retail dataset
@st.cache_data
def create_data():
    np.random.seed(42)
    n = 300

    customers = pd.DataFrame({
        "CustomerID": range(1, n + 1),
        "Age": np.random.randint(18, 66, n),
        "AnnualIncome": np.random.randint(15000, 120001, n),
        "SpendingScore": np.random.randint(1, 101, n),
        "PurchaseFrequency": np.random.randint(1, 31, n)
    })

    products = ["Milk", "Bread", "Eggs", "Coffee", "Tea",
                "Rice", "Biscuits", "Soap"]

    transactions = []
    for customer in range(n):
        basket = np.random.choice(
            products,
            size=np.random.randint(2, 6),
            replace=False
        )
        transactions.append({
            "CustomerID": customer + 1,
            **{product: product in basket for product in products}
        })

    return customers, pd.DataFrame(transactions)

customers, transactions = create_data()

# K-Means clustering
features = customers[
    ["Age", "AnnualIncome", "SpendingScore", "PurchaseFrequency"]
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
customers["Cluster"] = kmeans.fit_predict(scaled_features)

segment_names = {
    0: "Segment 1",
    1: "Segment 2",
    2: "Segment 3"
}

customers["Segment"] = customers["Cluster"].map(segment_names)

# Dashboard metrics
col1, col2, col3 = st.columns(3)
col1.metric("Total Customers", len(customers))
col2.metric("Customer Segments", customers["Cluster"].nunique())
col3.metric("Total Products", len(transactions.columns) - 1)

st.divider()

# Customer cluster visualization
st.subheader("1. Customer Segmentation")

fig = px.scatter(
    customers,
    x="AnnualIncome",
    y="SpendingScore",
    color="Segment",
    hover_data=["Age", "PurchaseFrequency"],
    title="Customer Clusters by Income and Spending"
)
st.plotly_chart(fig, use_container_width=True)

# Segment profiles
st.subheader("2. Segment Profiles")

profiles = customers.groupby("Segment")[
    ["Age", "AnnualIncome", "SpendingScore", "PurchaseFrequency"]
].mean().round(2)

st.dataframe(profiles, use_container_width=True)

fig2 = px.bar(
    profiles.reset_index(),
    x="Segment",
    y="SpendingScore",
    color="Segment",
    title="Average Spending Score by Segment"
)
st.plotly_chart(fig2, use_container_width=True)

# Association mining
st.subheader("3. Product Association Mining")

basket = transactions.drop(columns=["CustomerID"]).astype(bool)

frequent_items = apriori(
    basket,
    min_support=0.01,
    use_colnames=True
)

if not frequent_items.empty:
    rules = association_rules(
        frequent_items,
        metric="confidence",
        min_threshold=0.5
    )

    if not rules.empty:
        rules["Antecedents"] = rules["antecedents"].apply(
            lambda x: ", ".join(sorted(x))
        )
        rules["Consequents"] = rules["consequents"].apply(
            lambda x: ", ".join(sorted(x))
        )

        st.dataframe(
            rules[[
                "Antecedents", "Consequents",
                "support", "confidence", "lift"
            ]].sort_values("confidence", ascending=False),
            use_container_width=True
        )
    else:
        st.info("No association rules found with the selected confidence.")
else:
    st.info("No frequent product combinations found.")

# Business insights
st.subheader("4. Business Insights & Recommendations")

for segment, profile in profiles.iterrows():
    st.markdown(f"**{segment}**")
    st.write(
        f"Average income: ₹{profile['AnnualIncome']:,.0f} | "
        f"Spending score: {profile['SpendingScore']:.1f} | "
        f"Purchase frequency: {profile['PurchaseFrequency']:.1f}"
    )

    if profile["SpendingScore"] >= 60:
        st.write("Recommendation: Offer premium products, loyalty rewards and exclusive deals.")
    elif profile["AnnualIncome"] >= 60000:
        st.write("Recommendation: Provide personalized bundles and targeted promotions.")
    else:
        st.write("Recommendation: Use discounts, value packs and affordable product offers.")

st.success("Customer analysis completed successfully!")
