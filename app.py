import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Shopping Basket Analyzer", layout="wide")

# ---------- Load data & models (cached so it only runs once) ----------
@st.cache_data
def load_data():
    rules = pd.read_csv("rules_global.csv")
    customers = pd.read_csv("customer_clusters.csv")
    return rules, customers

@st.cache_resource
def load_model():
    return joblib.load("reorder_model.pkl")

try:
    rules, customers = load_data()
    clf = load_model()
except FileNotFoundError as e:
    st.error(
        f"Missing file: {e.filename}. Make sure app.py is in the same folder as "
        "rules_global.csv, customer_clusters.csv, and reorder_model.pkl."
    )
    st.stop()

# EDIT THIS once you've named your clusters based on their profile numbers
CLUSTER_NAMES = {
    0: "Segment 0",
    1: "Segment 1",
    2: "Segment 2",
    3: "Segment 3",
}

st.title("🛒 Smart Shopping Basket Analyzer")
st.caption("DMDW16 Project — Association Rules, Clustering & Classification")

tab1, tab2, tab3 = st.tabs(["🧺 Basket Builder", "👥 Customer Segments", "🔮 Reorder Predictor"])

# ================= TAB 1: Basket Builder =================
with tab1:
    st.header("Build a basket, get recommendations")
    all_items = sorted(set(rules["if_you_buy"]) | set(rules["you_also_buy"]))
    selected = st.multiselect("Items currently in the basket:", all_items)

    if selected:
        matches = rules[rules["if_you_buy"].isin(selected)]
        matches = matches[~matches["you_also_buy"].isin(selected)]
        matches = matches.sort_values("lift", ascending=False).drop_duplicates("you_also_buy").head(5)

        if len(matches):
            st.subheader("Recommended add-ons")
            for _, row in matches.iterrows():
                st.write(
                    f"**{row['you_also_buy']}** — confidence {row['confidence']:.2f}, "
                    f"lift {row['lift']:.1f}"
                )
        else:
            st.info("No strong recommendation for this combination yet. Try a different item.")
    else:
        st.info("Select one or more items above to see recommendations.")

    with st.expander("See all association rules"):
        st.dataframe(
            rules.sort_values("lift", ascending=False),
            use_container_width=True,
        )

# ================= TAB 2: Customer Segments =================
with tab2:
    st.header("Customer segments")

    profile = (
        customers.groupby("Cluster")[
            ["total_spent", "num_orders", "num_items", "avg_basket_value", "recency_days"]
        ]
        .mean()
        .round(1)
    )
    profile["num_customers"] = customers["Cluster"].value_counts().sort_index()
    profile.insert(0, "Segment name", [CLUSTER_NAMES.get(i, f"Segment {i}") for i in profile.index])
    st.dataframe(profile, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        counts = customers["Cluster"].value_counts().sort_index()
        ax.bar([CLUSTER_NAMES.get(i, f"Seg {i}") for i in counts.index], counts.values, color="teal")
        ax.set_ylabel("Number of customers")
        plt.xticks(rotation=20, ha="right")
        st.pyplot(fig)
    with col2:
        fig2, ax2 = plt.subplots()
        scatter = ax2.scatter(
            customers["total_spent"], customers["num_orders"],
            c=customers["Cluster"], cmap="tab10", alpha=0.6,
        )
        ax2.set_xlabel("Total spent")
        ax2.set_ylabel("Number of orders")
        st.pyplot(fig2)

    st.subheader("Look up a customer")
    cust_id = st.selectbox("Customer ID", customers["CustomerID"].sort_values())
    row = customers[customers["CustomerID"] == cust_id].iloc[0]
    seg_label = CLUSTER_NAMES.get(int(row["Cluster"]), f"Segment {int(row['Cluster'])}")
    st.metric("Segment", seg_label)
    st.write(row.to_frame().T)

# ================= TAB 3: Reorder Predictor =================
with tab3:
    st.header("Will this customer reorder soon?")
    st.caption("Predicts whether a customer will purchase again within the next 60 days.")

    c1, c2 = st.columns(2)
    with c1:
        total_spent = st.number_input("Total spent", min_value=0.0, value=1000.0, step=100.0)
        num_orders = st.number_input("Number of orders", min_value=1, value=5, step=1)
        num_items = st.number_input("Total items bought", min_value=1, value=100, step=10)
    with c2:
        avg_basket_value = st.number_input("Average basket value", min_value=0.0, value=50.0, step=5.0)
        cluster = st.selectbox(
            "Customer segment",
            sorted(customers["Cluster"].unique()),
            format_func=lambda i: CLUSTER_NAMES.get(i, f"Segment {i}"),
        )

    if st.button("Predict", type="primary"):
        X_new = pd.DataFrame(
            [[total_spent, num_orders, num_items, avg_basket_value, cluster]],
            columns=["total_spent", "num_orders", "num_items", "avg_basket_value", "Cluster"],
        )
        pred = clf.predict(X_new)[0]
        prob = clf.predict_proba(X_new)[0][1]

        if pred == 1:
            st.success(f"✅ Likely to reorder soon — confidence {prob:.0%}")
        else:
            st.warning(f"⚠️ Unlikely to reorder soon — confidence {1 - prob:.0%}")

st.divider()
st.caption("DMDW16 Project — Smart Shopping Basket Analyzer")
