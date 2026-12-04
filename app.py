
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Retail Analytics | Business Intelligence",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# 2. CUSTOM CSS - PREMIUM DASHBOARD THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #F5F7FC;
    color: #1E293B;
}

.block-container {
    padding: 2rem 2.5rem;
    max-width: 1500px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172554 0%, #1E1B4B 100%);
}

section[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"] [data-testid="stMultiSelect"] {
    background: #FFFFFF;
    border-radius: 8px;
}

/* Headings */
h1 {
    color: #172554 !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #1E293B !important;
    font-weight: 700 !important;
}

/* KPI Cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 22px 20px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(30, 41, 59, 0.05);
    transition: all 0.2s ease;
}

div[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

div[data-testid="stMetricValue"] {
    color: #312E81 !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

div[data-testid="stMetricDelta"] {
    font-weight: 600;
}

/* Chart containers */
div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 15px;
    padding: 12px;
    box-shadow: 0 4px 15px rgba(30, 41, 59, 0.04);
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background: #4F46E5;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #3730A3;
    color: white;
    border: none;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Captions */
.stCaption {
    color: #64748B;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv("data/superstore.csv")

    data["Order Date"] = pd.to_datetime(
        data["Order Date"], errors="coerce"
    )

    data["Ship Date"] = pd.to_datetime(
        data["Ship Date"], errors="coerce"
    )

    return data


df = load_data()


# --------------------------------------------------
# 4. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("📊 Retail Analytics")
st.sidebar.caption("Business Intelligence Platform")

st.sidebar.divider()

st.sidebar.subheader("Filters")

years = sorted(df["Order Date"].dt.year.dropna().unique())

selected_years = st.sidebar.multiselect(
    "Select Year",
    years,
    default=years
)

regions = sorted(df["Region"].dropna().unique())

selected_regions = st.sidebar.multiselect(
    "Select Region",
    regions,
    default=regions
)

categories = sorted(df["Category"].dropna().unique())

selected_categories = st.sidebar.multiselect(
    "Select Category",
    categories,
    default=categories
)


# --------------------------------------------------
# 5. FILTER DATA
# --------------------------------------------------

filtered_df = df[
    (df["Order Date"].dt.year.isin(selected_years)) &
    (df["Region"].isin(selected_regions)) &
    (df["Category"].isin(selected_categories))
].copy()



st.markdown("""
<div style="background: linear-gradient(110deg, #172554, #4338CA);
            padding: 30px;
            border-radius: 18px;
            margin-bottom: 25px;">

<div style="color:#C7D2FE; font-size:13px; font-weight:700;
            letter-spacing:2px;">
BUSINESS INTELLIGENCE PLATFORM
</div>

<p style="color:#DBEAFE; font-size:34px; font-weight:700; margin:10px 0; line-height:1.2;">
Retail Business Analytics
</p>

<p style="color:#E0E7FF; font-size:15px; margin-bottom:0;">
Sales performance, profitability and customer intelligence
</p>

</div>
""", unsafe_allow_html=True)

st.caption("Explore business performance using SQL, Python and Machine Learning.")
st.divider()

if filtered_df.empty:

    st.warning("No records found. Please change your filters.")

else:

    # --------------------------------------------------
    # 7. KPI METRICS
    # --------------------------------------------------

    revenue = filtered_df["Sales"].sum()
    profit = filtered_df["Profit"].sum()

    orders = filtered_df["Order ID"].nunique()
    customers = filtered_df["Customer ID"].nunique()

    profit_margin = (
        profit / revenue * 100 if revenue != 0 else 0
    )

    st.subheader("Business Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Revenue",
        f"${revenue:,.0f}"
    )

    c2.metric(
        "Total Profit",
        f"${profit:,.0f}"
    )

    c3.metric(
        "Total Orders",
        f"{orders:,}"
    )

    c4.metric(
        "Customers",
        f"{customers:,}"
    )

    c5.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    st.divider()


    # --------------------------------------------------
    # 8. CATEGORY ANALYSIS
    # --------------------------------------------------

    st.subheader("Sales Performance")

    category_data = (
        filtered_df.groupby("Category", as_index=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            category_data,
            x="Category",
            y=["Sales", "Profit"],
            barmode="group",
            title="Category-wise Sales and Profit",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # 9. MONTHLY SALES TREND
    # --------------------------------------------------

    monthly_data = (
        filtered_df.assign(
            Month=filtered_df["Order Date"].dt.to_period("M")
        )
        .groupby("Month", as_index=False)
        .agg(Sales=("Sales", "sum"))
    )

    monthly_data["Month"] = (
        monthly_data["Month"].astype(str)
    )

    with col2:

        fig = px.line(
            monthly_data,
            x="Month",
            y="Sales",
            markers=True,
            title="Monthly Revenue Trend",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)


    # --------------------------------------------------
    # 10. REGIONAL ANALYSIS
    # --------------------------------------------------

    st.subheader("Regional Performance")

    region_data = (
        filtered_df.groupby("Region", as_index=False)
        .agg(
            Sales=("Sales", "sum"),
            Profit=("Profit", "sum")
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            region_data,
            x="Region",
            y=["Sales", "Profit"],
            barmode="group",
            title="Region-wise Performance",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------------------------
    # 11. DISCOUNT ANALYSIS
    # --------------------------------------------------

    with col2:

        fig = px.scatter(
            filtered_df,
            x="Discount",
            y="Profit",
            color="Category",
            opacity=0.6,
            title="Discount vs Profit",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)


    # --------------------------------------------------
    # 12. CUSTOMER SEGMENTATION - RFM
    # --------------------------------------------------

    st.divider()
    st.header("Customer Intelligence")

    st.markdown(
        "Customer segmentation using RFM analysis and K-Means clustering."
    )

    # Use complete dataset for stable customer segments,
    # independent of dashboard sales filters.

    reference_date = (
        df["Order Date"].max() + pd.Timedelta(days=1)
    )

    rfm = df.groupby("Customer ID").agg(
        Recency=(
            "Order Date",
            lambda x: (reference_date - x.max()).days
        ),
        Frequency=("Order ID", "nunique"),
        Monetary=("Sales", "sum")
    )

    scaler = StandardScaler()

    rfm_scaled = scaler.fit_transform(rfm)

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    cluster_summary = rfm.groupby("Cluster").agg(
        Customers=("Recency", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean")
    )

    # Assign business-friendly names based on
    # actual cluster characteristics.

    at_risk_cluster = cluster_summary["Avg_Recency"].idxmax()

    high_value_cluster = (
        cluster_summary
        .drop(index=at_risk_cluster)["Avg_Monetary"]
        .idxmax()
    )

    labels = {}

    for cluster in cluster_summary.index:

        if cluster == at_risk_cluster:
            labels[cluster] = "At-Risk Customers"

        elif cluster == high_value_cluster:
            labels[cluster] = "High-Value Customers"

        else:
            labels[cluster] = "Regular Customers"

    rfm["Customer Segment"] = rfm["Cluster"].map(labels)

    # Customer segmentation KPIs

    total_segments = rfm["Customer ID"].nunique() if "Customer ID" in rfm.columns else len(rfm)

    c1, c2, c3 = st.columns(3)

    for col, segment in zip(
        [c1, c2, c3],
        ["High-Value Customers", "Regular Customers", "At-Risk Customers"]
    ):

        count = (
            rfm["Customer Segment"] == segment
        ).sum()

        col.metric(segment, f"{count:,}")


    # Segmentation charts

    col1, col2 = st.columns(2)

    with col1:

        fig = px.scatter(
            rfm,
            x="Recency",
            y="Monetary",
            color="Customer Segment",
            size="Frequency",
            hover_data=["Frequency"],
            title="RFM Customer Segmentation",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:

        segment_counts = (
            rfm["Customer Segment"]
            .value_counts()
            .rename_axis("Segment")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.45,
            title="Customer Segment Distribution",
            template="plotly_white"
        )
        fig.update_layout(
            font=dict(
                family="Arial",
                color="#334155"
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            title_font=dict(
                size=17,
                color="#172554"
            ),
            margin=dict(l=25, r=25, t=55, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)


    # --------------------------------------------------
    # 13. MODEL EVALUATION
    # --------------------------------------------------

    score = silhouette_score(
        rfm_scaled,
        rfm["Cluster"]
    )

    st.metric(
        "K-Means Silhouette Score",
        f"{score:.3f}"
    )

    st.caption(
        "The score measures how well-separated the customer clusters are."
    )

    st.subheader("Customer Segment Summary")

    summary = rfm.groupby("Customer Segment").agg(
        Customers=("Recency", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean")
    ).round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )


    # --------------------------------------------------
    # 14. BUSINESS INSIGHTS
    # --------------------------------------------------

    st.divider()

    st.header("Business Insights & Recommendations")

    best_category = category_data.loc[
        category_data["Profit"].idxmax()
    ]

    best_region = region_data.loc[
        region_data["Profit"].idxmax()
    ]

    furniture = category_data[
        category_data["Category"] == "Furniture"
    ]

    st.markdown(
        f"""
        **1. Best-performing category**

        {best_category['Category']} generates the highest
        profit among the selected categories.

        **2. Regional performance**

        {best_region['Region']} is the strongest region
        by total profit in the current selection.

        **3. Customer retention**

        Focus on re-engaging at-risk customers through
        targeted campaigns.

        **4. Customer loyalty**

        Reward high-value customers with personalised
        loyalty programmes.

        **5. Discount strategy**

        Review high-discount transactions and investigate
        their impact on profitability.
        """
    )


    # --------------------------------------------------
    # 15. DATA PREVIEW
    # --------------------------------------------------

    with st.expander("View filtered transaction data"):

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

    st.success(
        "Analytics dashboard loaded successfully!"
    )


# --------------------------------------------------
# 16. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Retail Business Analytics & Customer Intelligence | "
    "Built with Python, Streamlit, Plotly and Scikit-learn"
)
