import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D

st.set_page_config(page_title="Customer Segmentation", layout="wide")

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align:center; color:#4CAF50;'>🛍️ Customer Segmentation Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>Using K-Means Clustering</h4>", unsafe_allow_html=True)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("📂 Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ---------------- PREVIEW ----------------
    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # ---------------- FEATURE SELECTION ----------------
    st.subheader("⚙️ Select Features")
    features = st.multiselect(
        "Choose features for clustering",
        df.columns,
        default=["Annual Income (k$)", "Spending Score (1-100)"]
    )

    if len(features) < 2:
        st.warning("⚠️ Please select at least 2 features")
        st.stop()

    X = df[features]

    # ---------------- ELBOW METHOD ----------------
    st.subheader("📈 Elbow Method")

    inertia = []
    K_range = range(1, 11)

    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=0)
        kmeans.fit(X)
        inertia.append(kmeans.inertia_)

    fig1, ax1 = plt.subplots()
    ax1.plot(K_range, inertia, marker='o')
    ax1.set_title("Elbow Method")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia")

    st.pyplot(fig1)
    st.info("👉 Choose K where the graph bends (elbow point)")

    # ---------------- K SELECTION ----------------
    k = st.slider("🎯 Select number of clusters", 2, 10, 5)

    # ---------------- MODEL ----------------
    kmeans = KMeans(n_clusters=k, random_state=0)
    y_kmeans = kmeans.fit_predict(X)

    df["Cluster"] = y_kmeans

    # ---------------- METRICS ----------------
    st.subheader("📊 Quick Insights")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", len(df))
    col2.metric("Number of Clusters", k)
    col3.metric("Features Used", len(features))

    # ---------------- CLUSTER LABELS ----------------
    st.subheader("🏷️ Cluster Labels")

    cluster_labels = {}

    for i in range(k):
        cluster_data = df[df["Cluster"] == i]

        avg_income = cluster_data["Annual Income (k$)"].mean() if "Annual Income (k$)" in df else 0
        avg_spending = cluster_data["Spending Score (1-100)"].mean() if "Spending Score (1-100)" in df else 0

        if avg_income > 70 and avg_spending > 70:
            label = "💎 Premium Customers"
        elif avg_income > 70 and avg_spending < 40:
            label = "💰 Rich but Low Spenders"
        elif avg_income < 40 and avg_spending > 70:
            label = "🛍️ Budget High Spenders"
        else:
            label = "📉 Regular Customers"

        cluster_labels[i] = label

    for key, value in cluster_labels.items():
        st.write(f"Cluster {key}: {value}")

    # ---------------- INSIGHTS ----------------
    st.subheader("📊 Cluster Insights")

    for i in range(k):
        cluster_data = df[df["Cluster"] == i]

        st.markdown(f"### Cluster {i}")
        st.write(f"Customers: {len(cluster_data)}")
        st.write(f"Avg Income: {cluster_data['Annual Income (k$)'].mean():.2f}")
        st.write(f"Avg Spending: {cluster_data['Spending Score (1-100)'].mean():.2f}")

    # ---------------- 2D GRAPH WITH LEGEND ----------------
    st.subheader("📊 2D Visualization")

    fig2, ax2 = plt.subplots()

    scatter = ax2.scatter(
        X.iloc[:, 0],
        X.iloc[:, 1],
        c=y_kmeans,
        cmap='viridis'
    )

    legend1 = ax2.legend(*scatter.legend_elements(), title="Clusters")
    ax2.add_artist(legend1)

    ax2.set_xlabel(features[0])
    ax2.set_ylabel(features[1])
    ax2.set_title("Customer Segmentation")

    st.pyplot(fig2)

    # ---------------- 3D GRAPH ----------------
    if len(features) >= 3:
        st.subheader("📊 3D Visualization")

        fig3 = plt.figure()
        ax3 = fig3.add_subplot(111, projection='3d')

        scatter3d = ax3.scatter(
            X.iloc[:, 0],
            X.iloc[:, 1],
            X.iloc[:, 2],
            c=y_kmeans,
            cmap='viridis'
        )

        ax3.set_xlabel(features[0])
        ax3.set_ylabel(features[1])
        ax3.set_zlabel(features[2])

        st.pyplot(fig3)

    # ---------------- CLUSTER MEANING ----------------
    st.subheader("📌 Cluster Meaning")

    for key, value in cluster_labels.items():
        st.write(f"Cluster {key} → {value}")

    # ---------------- DOWNLOAD ----------------
    csv = df.to_csv(index=False)
    st.download_button("⬇️ Download Results", csv, "segmented_customers.csv")

    # ---------------- THEORY ----------------
    st.subheader("📚 About K-Means")

    st.write("""
    K-Means is an unsupervised machine learning algorithm used to group data into clusters.
    It works by minimizing the distance between data points and cluster centroids.
    The Elbow Method helps determine the optimal number of clusters.
    """)

#     st.success("✅ Project Completed Successfully!")

# else:
#     st.warning("👆 Upload dataset to start")
