"""Product Recommendations dashboard page."""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


CATEGORIES = ["electronics", "furniture", "apparel", "sport", "beauty", "kids", "food"]
BRANDS = ["Samsung", "Apple", "Nike", "Adidas", "H&M", "Sony", "LG", "Bosch"]


def _sample_recommendations(customer_id: int, n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(customer_id)
    return pd.DataFrame({
        "rank": range(1, n + 1),
        "product_id": rng.integers(10000, 99999, n),
        "category": rng.choice(CATEGORIES, n),
        "brand": rng.choice(BRANDS, n),
        "price": rng.uniform(10, 500, n).round(2),
        "predicted_score": sorted(rng.uniform(3, 5, n).round(4), reverse=True),
        "match_pct": sorted(rng.integers(60, 100, n), reverse=True),
    })


def _customer_history(customer_id: int) -> pd.DataFrame:
    rng = np.random.default_rng(customer_id + 1)
    n = 15
    return pd.DataFrame({
        "product_id": rng.integers(10000, 99999, n),
        "category": rng.choice(CATEGORIES, n),
        "brand": rng.choice(BRANDS, n),
        "price": rng.uniform(5, 300, n).round(2),
        "quantity": rng.integers(1, 5, n),
        "purchase_date": pd.date_range(end="2024-11-01", periods=n, freq="14D"),
    })


def render():
    st.title("🎯 Product Recommendations")
    st.markdown("SVD Collaborative Filtering — personalised product suggestions per customer.")

    # ── Customer input ────────────────────────────────────────────────────────
    col1, col2 = st.columns([2, 1])
    with col1:
        customer_id = st.number_input(
            "Enter Customer ID", min_value=1000, max_value=99999, value=17850
        )
    with col2:
        top_n = st.slider("Top N Recommendations", 5, 25, 10)

    if st.button("🔄 Generate Recommendations", type="primary"):
        st.session_state["rec_customer"] = customer_id
        st.session_state["rec_n"] = top_n

    if "rec_customer" not in st.session_state:
        st.info("Enter a customer ID and click 'Generate Recommendations' to begin.")
        return

    cid = st.session_state["rec_customer"]
    n = st.session_state["rec_n"]

    recs = _sample_recommendations(cid, n)
    history = _customer_history(cid)

    # ── Customer profile ──────────────────────────────────────────────────────
    st.markdown(f"### Customer `{cid}` — Recommendation Profile")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📦 Past Purchases", len(history))
    c2.metric("🎯 Recommendations", len(recs))
    c3.metric("💰 Total Spend", f"£{history['price'].sum() * history['quantity'].sum():,.0f}")
    c4.metric("⭐ Top Category", history["category"].mode()[0].title())

    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("📋 Recommended Products")
        display_recs = recs.copy()
        display_recs["match"] = display_recs["match_pct"].astype(str) + "%"
        display_recs["price"] = "£" + display_recs["price"].astype(str)
        st.dataframe(
            display_recs[["rank", "product_id", "category", "brand", "price", "match"]],
            use_container_width=True,
            hide_index=True,
        )

    with col4:
        st.subheader("🔠 Recommendation Score by Category")
        cat_scores = recs.groupby("category")["predicted_score"].mean().reset_index()
        fig = px.bar(
            cat_scores.sort_values("predicted_score"),
            x="predicted_score", y="category", orientation="h",
            color="predicted_score", color_continuous_scale="viridis",
            labels={"predicted_score": "Avg Score", "category": "Category"},
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0", coloraxis_showscale=False, height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Recommendation Confidence ─────────────────────────────────────────────
    st.subheader("📈 Recommendation Confidence Scores")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=recs["rank"], y=recs["match_pct"],
        marker=dict(
            color=recs["match_pct"],
            colorscale="RdYlGn",
            showscale=False,
        ),
        text=recs["brand"],
        hovertemplate="<b>Rank %{x}</b><br>Match: %{y}%<br>Brand: %{text}<extra></extra>",
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0",
        xaxis_title="Recommendation Rank",
        yaxis_title="Match Confidence (%)",
        yaxis=dict(range=[0, 105]),
        height=300,
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Purchase History ──────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📜 Customer Purchase History"):
        st.dataframe(history, use_container_width=True, hide_index=True)

    # ── Category Analysis ─────────────────────────────────────────────────────
    col5, col6 = st.columns(2)
    with col5:
        st.subheader("📊 Past Purchase Categories")
        cat_hist = history["category"].value_counts().reset_index()
        fig3 = px.pie(cat_hist, names="category", values="count", hole=0.4,
                      color_discrete_sequence=px.colors.qualitative.Vivid)
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            margin=dict(t=10, b=10), height=300,
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col6:
        st.subheader("💡 Category Overlap (History vs Recs)")
        hist_cats = set(history["category"])
        rec_cats = set(recs["category"])
        labels = ["History Only", "Common", "Recs Only"]
        values = [
            len(hist_cats - rec_cats),
            len(hist_cats & rec_cats),
            len(rec_cats - hist_cats),
        ]
        fig4 = px.pie(
            names=labels, values=values, hole=0.4,
            color_discrete_sequence=["#0f3460", "#e94560", "#533483"],
        )
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            margin=dict(t=10, b=10), height=300,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── Download ──────────────────────────────────────────────────────────────
    st.download_button(
        "📥 Export Recommendations CSV",
        recs.to_csv(index=False),
        file_name=f"recommendations_customer_{cid}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    render()

