import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px

st.set_page_config(
    page_title="USA Home Price Estimator",
    layout="wide",
)


@st.cache_resource
def load_model_artifacts():
    """Load the trained model and location mappings once into memory."""
    model = joblib.load('estimate_model.joblib')
    city_map = joblib.load('city_map.joblib')
    state_map = joblib.load('state_map.joblib')
    metadata = joblib.load('metadata.joblib')

    return model, city_map, state_map, metadata


@st.cache_data
def load_locations():
    """Load the city/state reference table once and cache it across reruns."""
    return pd.read_csv('location_reference.csv')


model, city_map, state_map, metadata = load_model_artifacts()
df_locations = load_locations()

st.logo("resources/logo.svg", size="large")

st.sidebar.title("Home Price Estimator", text_alignment="center")
st.sidebar.markdown("Select your options:", text_alignment="center")

# Property feature inputs
st.sidebar.subheader("Features", text_alignment="center")
beds = st.sidebar.slider("Number of bedrooms:", min_value=1, max_value=10, value=3)
baths = st.sidebar.slider("Number of bathrooms:", min_value=1, max_value=10, value=2)
size = st.sidebar.slider("Square Footage:", min_value=200, max_value=15000, value=1800, step=50)

# Location inputs
st.sidebar.subheader('Location', text_alignment="center")
states = sorted(state_map.keys())
selected_state = st.sidebar.selectbox("Select State:", states)

filtered_cities = df_locations[df_locations['state'] == selected_state]['city'].unique()
filtered_cities = sorted([c for c in filtered_cities if c in city_map])
selected_city = st.sidebar.selectbox("Select City:", filtered_cities)

# Run prediction and render dashboard tabs
if st.sidebar.button("Estimate Price", type="primary", use_container_width=True):
    state_val = state_map.get(selected_state, metadata['state_val'])
    city_val = city_map.get(selected_city, metadata['city_val'])

    input_df = pd.DataFrame({
        'bed': [beds],
        'bath': [baths],
        'city_mapping': [city_val],
        'state_mapping': [state_val],
        'house_size': [size],
    })

    prediction = model.predict(input_df)[0]

    # Estimate valuation uncertainty from the individual trees in the forest
    tree_preds = [tree.predict(input_df.to_numpy())[0] for tree in model.estimators_]
    low_val, high_val = np.percentile(tree_preds, [10, 90])

    # Compute domain KPIs
    price_per_sqft = prediction / size
    diff_vs_city = prediction - city_val
    pct_vs_city = (diff_vs_city / city_val) * 100 if city_val else 0.0

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Estimated Market Value",
        f"${prediction:,.0f}",
        f"{diff_vs_city:+,.0f} ({pct_vs_city:+.1f}%) vs. city avg",
    )
    col2.metric("Price per Sq. Ft.", f"${price_per_sqft:,.0f} / sqft")
    col3.metric("Likely Range (10th–90th)", f"\\${low_val:,.0f} – \\${high_val:,.0f}")

    st.info(f"Location: {selected_city}, {selected_state} | Configuration: {beds} bd / {baths} ba | Size: {size:,} sqft")

    st.divider()
    st.header("Market Insight and Data Analysis", text_alignment="center")
    st.text("Explore the factors influencing your home's value and how it compares to the market.", text_alignment="center")

    tab1, tab2, tab3 = st.tabs(["Price Factors", "Price Trend", "Market Comparison"])

    # Tab 1: Global feature importances
    with tab1:
        st.subheader("Biggest Price Factors")
        price_factors = pd.DataFrame({
            'Features': ['Bedrooms', 'Bathrooms', 'City Location', 'State Location', 'Size'],
            'Price Factor': model.feature_importances_.round(4),
        })

        fig_factors = px.bar(price_factors, x='Features', y='Price Factor')
        fig_factors.update_layout(xaxis=dict(fixedrange=True), yaxis=dict(fixedrange=True))

        st.plotly_chart(fig_factors, config={'scrollZoom': False, 'displayModeBar': False})

        st.text("The chart shows the relative importance of each feature in determining home value. Size and location are the most influential, followed by bedrooms and bathrooms.", text_alignment="center")

    # Tab 2: Batched price trend across square footage multipliers
    with tab2:
        st.subheader('Price by Square Footage')
        size_options = [size * 0.5, size * 0.75, size, size * 1.25, size * 1.5]
        trend_input = pd.DataFrame({
            'bed': [beds] * len(size_options),
            'bath': [baths] * len(size_options),
            'city_mapping': [city_val] * len(size_options),
            'state_mapping': [state_val] * len(size_options),
            'house_size': size_options,
        })
        trend_results = model.predict(trend_input)

        trend_data = pd.DataFrame({
            'Square Footage': size_options,
            'Estimated Price': trend_results,
        })

        fig_line = px.line(trend_data, x='Square Footage', y='Estimated Price', markers=True)
        fig_line.update_layout(yaxis_tickformat='$,.0f')
        st.plotly_chart(fig_line)

        st.text("The plot shows how estimated prices change with different square footage values, while keeping other features constant. It helps you understand the impact of size on home value.", text_alignment="center")

    # Tab 3: Estimate compared to city and state averages
    with tab3:
        st.subheader("Market Comparison")

        compare_data = pd.DataFrame({
            'Location': ['Your Estimate', f'{selected_city} Avg', f'{selected_state} Avg'],
                        'Price': [prediction, city_val, state_val]
        })

        fig_bar = px.bar(compare_data, x='Location', y='Price', color='Location', text_auto='$,.0f')
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(yaxis_tickformat='$,.0f', showlegend=False)
        st.plotly_chart(fig_bar)

        st.text("The comparison shows your home’s estimated value against the average prices in your city and state, providing context for its local market position.", text_alignment="center")

else:
    st.title("USA Home Price Estimator", text_alignment="center")
    st.caption("Instant residential property valuations powered by a Random Forest model trained on 1M+ US real estate listings.", text_alignment="center")
    st.divider()

    st.info("Configure property features and location in the sidebar, then click **Estimate Price** to generate a valuation.")
    st.markdown("### What You Get", text_alignment="center")
    st.markdown(
        "- **Market Valuation & Range:** Point estimate paired with a 10th–90th percentile confidence interval.\n"
        "- **Local Benchmarks:** Price per sq. ft. and comparison against city and state averages.\n"
        "- **Size Sensitivity:** Interactive trend showing how square footage impacts value in your area.",
        text_alignment="center"
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Training Records", "1.07M+")
    m2.metric("States Covered", f"{len(state_map)}")
    m3.metric("Cities Covered", f"{len(city_map):,}")
    st.divider()

    st.image("resources/landing_image.svg", width="stretch")
