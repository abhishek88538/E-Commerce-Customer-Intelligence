"""Business Overview dashboard page."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _get_sample_data() -> pd.DataFrame:
    """Generate sample RFM data for demo."""
    rng = np.random.default_rng(42)
    n = 1500
    return pd.DataFrame({
        "customer_id": range(1000, 1000 + n),
        "recency": rng.integers(1, 365, n),
        "frequency": rng.integers(1, 50, n),
        "monetary": rng.exponential(300, n).round(2),
        "customer_segment": rng.choice(
            ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost Customers"],
            n, p=[0.15, 0.25, 0.25, 0.20, 0.15]
        ),
        "is_churned": rng.choice([0, 1], n, p=[0.65, 0.35]),
        "churn_prob": rng.beta(2, 5, n).round(4),
    })


def render():
    st.title("📊 Business Overview")

    df = _get_sample_data()
    total = len(df)
    churned = df["is_churned"].sum()
    churn_rate = churned / total
    total_revenue = df["monetary"].sum()
    avg_clv = df["monetary"].mean()

    # ── KPI Row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Total Customers", f"{total:,}", "+124 this month")
    c2.metric("⚠️ Churned Customers", f"{churned:,}", f"{churn_rate:.1%} rate", delta_color="inverse")
    c3.metric("💰 Total Revenue", f"£{total_revenue:,.0f}", "+12.3% YoY")
    c4.metric("🎯 Avg CLV", f"£{avg_clv:,.0f}", "+£45 vs last quarter")

    st.markdown("---")

    # ── Charts Row 1 ─────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Segment Distribution")
        seg_counts = df["customer_segment"].value_counts().reset_index()
        colors = ["#e94560", "#0f3460", "#533483", "#e8b4b8", "#a8d5e5"]
        fig = px.pie(
            seg_counts, names="customer_segment", values="count",
            color_discrete_sequence=colors,
            hole=0.45,
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", legend_font_color="#e2e8f0",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Revenue Distribution by Segment")
        seg_revenue = df.groupby("customer_segment")["monetary"].sum().reset_index()
        fig2 = px.bar(
            seg_revenue.sort_values("monetary", ascending=True),
            x="monetary", y="customer_segment", orientation="h",
            color="monetary", color_continuous_scale="viridis",
            labels={"monetary": "Total Revenue (£)", "customer_segment": "Segment"},
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", coloraxis_showscale=False,
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Charts Row 2 ─────────────────────────────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("RFM Scatter: Recency vs Frequency")
        fig3 = px.scatter(
            df.sample(500, random_state=42),
            x="recency", y="frequency", color="customer_segment",
            size="monetary", size_max=20, opacity=0.7,
            color_discrete_sequence=colors,
            labels={"recency": "Recency (days)", "frequency": "Purchase Frequency"},
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Churn Probability Distribution")
        fig4 = px.histogram(
            df, x="churn_prob", nbins=40,
            color_discrete_sequence=["#e94560"],
            labels={"churn_prob": "Churn Probability", "count": "Customers"},
        )
        fig4.add_vline(x=0.5, line_dash="dash", line_color="yellow",
                       annotation_text="Decision Threshold")
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", bargap=0.05,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── Data Table ────────────────────────────────────────────────────────────
    st.subheader("Customer Overview Table")
    st.dataframe(
        df[["customer_id", "recency", "frequency", "monetary",
            "customer_segment", "churn_prob"]].head(100),
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    render()

