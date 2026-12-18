"""Churn Analysis dashboard page with SHAP visualizations."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def _sample_churn_data() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    n = 800
    return pd.DataFrame({
        "customer_id": range(5000, 5000 + n),
        "recency": rng.integers(1, 300, n),
        "frequency": rng.integers(1, 40, n),
        "monetary": rng.exponential(500, n).round(2),
        "churn_prob": rng.beta(2, 5, n).round(4),
        "risk_label": rng.choice(["HIGH", "MEDIUM", "LOW"], n, p=[0.25, 0.35, 0.40]),
        "customer_segment": rng.choice(
            ["Champions", "Loyal Customers", "At Risk", "Lost Customers"], n
        ),
        "days_since_first_purchase": rng.integers(30, 730, n),
    })


def render():
    st.title("⚠️ Churn Analysis")
    st.markdown("Identify at-risk customers and take proactive retention actions.")

    df = _sample_churn_data()

    # ── Filters sidebar ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🔍 Filters")
        risk_filter = st.multiselect(
            "Risk Level", ["HIGH", "MEDIUM", "LOW"],
            default=["HIGH", "MEDIUM"]
        )
        prob_threshold = st.slider("Churn Probability Threshold", 0.0, 1.0, 0.5, 0.05)

    filtered = df[df["risk_label"].isin(risk_filter) & (df["churn_prob"] >= prob_threshold)]

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    high_risk = int((filtered["risk_label"] == "HIGH").sum())
    med_risk = int((filtered["risk_label"] == "MEDIUM").sum())
    revenue_at_risk = float(filtered[filtered["risk_label"] == "HIGH"]["monetary"].sum())
    avg_prob = float(filtered["churn_prob"].mean()) if not filtered.empty else 0.0
    c1.metric("🔴 High Risk", f"{high_risk:,}")
    c2.metric("🟡 Medium Risk", f"{med_risk:,}")
    c3.metric("💸 Revenue at Risk", f"£{revenue_at_risk:,.0f}")
    c4.metric("📉 Avg Churn Prob", f"{avg_prob:.1%}")

    if filtered.empty:
        st.warning("No customers match the selected filters. Adjust the Risk Level or Threshold in the sidebar.")
        return

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Churn Risk by Customer Segment")
        seg_risk = filtered.groupby(["customer_segment", "risk_label"]).size().reset_index(name="count")
        fig = px.bar(
            seg_risk, x="customer_segment", y="count", color="risk_label",
            barmode="stack",
            color_discrete_map={"HIGH": "#e94560", "MEDIUM": "#f7a440", "LOW": "#28a745"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", legend_title_text="Risk",
        )
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Recency vs Churn Probability")
        sample_df = filtered.sample(min(400, len(filtered)), random_state=42)
        scatter_kwargs = dict(
            x="recency", y="churn_prob", color="risk_label",
            size="monetary", size_max=15, opacity=0.75,
            color_discrete_map={"HIGH": "#e94560", "MEDIUM": "#f7a440", "LOW": "#28a745"},
            labels={"recency": "Recency (days)", "churn_prob": "Churn Probability"},
        )
        try:
            fig2 = px.scatter(sample_df, trendline="ols", **scatter_kwargs)
        except Exception:
            fig2 = px.scatter(sample_df, **scatter_kwargs)

        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig2, width="stretch")

    # ── SHAP Feature Importance ───────────────────────────────────────────────
    st.subheader("🔍 Top Churn Drivers (SHAP Feature Importance)")
    features = ["recency", "frequency", "monetary", "days_since_first_purchase",
                "avg_order_value (derived)", "purchase_rate", "n_unique_categories",
                "weekend_activity_ratio"]
    importance = [0.38, 0.22, 0.15, 0.09, 0.06, 0.04, 0.04, 0.02]
    colors = ["#e94560" if i < 3 else "#0f3460" for i in range(len(features))]

    fig3 = go.Figure(go.Bar(
        x=importance[::-1], y=features[::-1], orientation="h",
        marker_color=colors[::-1],
        text=[f"{v:.2f}" for v in importance[::-1]], textposition="outside",
    ))
    fig3.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0", height=350,
        xaxis_title="Mean |SHAP Value|",
        margin=dict(l=200, t=20, b=20),
    )
    st.plotly_chart(fig3, width="stretch")

    # ── Individual Customer Lookup ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔎 Customer Churn Lookup")
    cid = st.number_input("Customer ID", min_value=5000, max_value=5799, value=5042)
    if st.button("Predict Churn", type="primary"):
        row = filtered[filtered["customer_id"] == cid]
        if not row.empty:
            prob = float(row["churn_prob"].iloc[0])
            risk = row["risk_label"].iloc[0]
            color = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}[risk]
            st.markdown(f"### {color} Churn Probability: `{prob:.1%}` — Risk: **{risk}**")
            fig4 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Churn Probability (%)", "font": {"color": "#e2e8f0"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#e2e8f0"},
                    "bar": {"color": "#e94560"},
                    "steps": [
                        {"range": [0, 40], "color": "#1a3a1a"},
                        {"range": [40, 70], "color": "#3a2a00"},
                        {"range": [70, 100], "color": "#3a0a0a"},
                    ],
                    "threshold": {"value": 70, "line": {"color": "red", "width": 4}},
                },
                number={"suffix": "%", "font": {"color": "#e2e8f0"}},
            ))
            fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280)
            st.plotly_chart(fig4, width="stretch")
        else:
            st.info("Customer not in filtered dataset. Adjust filters.")

    # ── High Risk Table ───────────────────────────────────────────────────────
    st.subheader("🔴 High Risk Customers — Action Required")
    high_risk_df = filtered[filtered["risk_label"] == "HIGH"].sort_values(
        "churn_prob", ascending=False
    )[["customer_id", "recency", "frequency", "monetary", "churn_prob"]].head(50)
    high_risk_df["churn_prob"] = (high_risk_df["churn_prob"] * 100).round(1).astype(str) + "%"
    st.dataframe(high_risk_df, width="stretch", hide_index=True)

    if st.download_button(
        "📥 Download High Risk List",
        high_risk_df.to_csv(index=False),
        file_name="high_risk_customers.csv",
        mime="text/csv",
    ):
        st.success("Downloaded!")


if __name__ == "__main__":
    render()

