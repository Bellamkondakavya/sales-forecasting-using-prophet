import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

st.set_page_config(
    page_title="📈 Sales Forecasting Dashboard",
    layout="wide"
)

st.title("📈 Walmart Sales Forecasting Dashboard")

st.markdown(
    "🔍 Analyze historical sales trends and forecast future revenue using Prophet."
)

df = pd.read_csv(
    r"C:\Users\Bellamkonda Kavya\OneDrive\Documents\INTERNSHIPS\sales-forecasting-using-prophet\data\train.csv"
)

df['Date'] = pd.to_datetime(df['Date'])

st.sidebar.header("⚙️ Dashboard Filters")

selected_store = st.sidebar.selectbox(
    "🏪 Select Store",
    options=sorted(df['Store'].unique())
)

filtered_df = df[df['Store'] == selected_store]

total_sales = filtered_df['Weekly_Sales'].sum()
avg_sales = filtered_df['Weekly_Sales'].mean()
max_sales = filtered_df['Weekly_Sales'].max()

col1, col2, col3 = st.columns(3)

col1.metric("💰 Total Sales", f"${total_sales:,.0f}")
col2.metric("📊 Average Sales", f"${avg_sales:,.0f}")
col3.metric("🚀 Highest Sales", f"${max_sales:,.0f}")

st.divider()

st.subheader("🗂️ Dataset Preview")

st.dataframe(
    filtered_df.head(),
    use_container_width=True,
    height=180
)

forecast_df = filtered_df[['Date', 'Weekly_Sales']]

forecast_df = forecast_df.groupby('Date')['Weekly_Sales'].sum().reset_index()

forecast_df = forecast_df.rename(columns={
    'Date': 'ds',
    'Weekly_Sales': 'y'
})

model = Prophet()

model.fit(forecast_df)

future = model.make_future_dataframe(periods=90)

forecast = model.predict(future)

top_left, top_right = st.columns([1,1])

with top_left:
    st.subheader("📅 Forecasted Sales")

    st.dataframe(
        forecast[['ds', 'yhat']].tail(10),
        use_container_width=True,
        height=260
    )

with top_right:
    st.subheader("📈 Forecast Graph")

    fig1 = model.plot(forecast)

    fig1.set_size_inches(3.5, 2)

    for ax in fig1.axes:
        ax.tick_params(axis='x', labelsize=5)
        ax.tick_params(axis='y', labelsize=5)
        ax.title.set_fontsize(7)

    st.pyplot(fig1)

bottom_col1, bottom_col2 = st.columns(2)

with bottom_col1:
    st.subheader("📉 Sales Trend")

    fig2, ax = plt.subplots(figsize=(3.5,2))

    ax.plot(
        forecast_df['ds'],
        forecast_df['y']
    )

    ax.tick_params(axis='x', labelsize=5)

    ax.tick_params(axis='y', labelsize=5)

    ax.set_xlabel("")

    ax.set_ylabel("")

    st.pyplot(fig2)

with bottom_col2:
    st.subheader("🌍 Seasonal Trends")

    fig3 = model.plot_components(forecast)

    fig3.set_size_inches(3.5, 2)

    for ax in fig3.axes:
        ax.tick_params(axis='x', labelsize=5)
        ax.tick_params(axis='y', labelsize=5)
        ax.title.set_fontsize(7)

    st.pyplot(fig3)

st.markdown("---")

st.markdown(
    "✨ Built using Python, Prophet, Pandas, Matplotlib, and Streamlit."
)