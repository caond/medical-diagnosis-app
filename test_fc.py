import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

# -----------------------------------------------------------
# 1. Data Generation and Setup Function
# -----------------------------------------------------------

@st.cache_data
def load_data(initial_months=60):
    """Generates the dummy time series data."""
    date_rng = pd.date_range(start='2020-01-01', periods=initial_months, freq='MS')
    
    # Create data with trend and noise
    np.random.seed(42) 
    base_sales = np.random.randint(50, 100, size=len(date_rng))
    trend = np.arange(len(date_rng)) * 2
    data = base_sales + trend + np.random.normal(0, 5, size=len(date_rng))

    df = pd.DataFrame({'Date': date_rng, 'Value': data})
    df.set_index('Date', inplace=True)
    return df

# -----------------------------------------------------------
# 2. Forecasting Function
# -----------------------------------------------------------

@st.cache_resource
def run_arima_forecast(df, order=(5, 1, 0), forecast_steps=12):
    """Fits the ARIMA model and generates a forecast."""
    
    # Fit the model on the entire dataset
    model = ARIMA(df['Value'], order=order)
    model_fit = model.fit()

    # Generate the forecast for future steps
    final_forecast = model_fit.predict(start=len(df),
                                     end=len(df) + forecast_steps - 1,
                                     typ='levels')
    
    # Create index for the forecast
    last_date = df.index[-1]
    forecast_index = pd.date_range(start=last_date, periods=forecast_steps + 1, freq='MS')[1:]
    
    forecast_series = pd.Series(final_forecast, index=forecast_index)
    
    return forecast_series

# -----------------------------------------------------------
# 3. Streamlit App Interface
# -----------------------------------------------------------

# Set page configuration
st.set_page_config(
    page_title="ARIMA Time Series Forecast App",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 Simple Time Series Forecasting App (ARIMA)")
st.write("Use the sidebar to adjust the model parameters and forecast horizons.")
st.markdown("---")

# Sidebar for controls
st.sidebar.header("Model Parameters")
p_param = st.sidebar.slider("AR Term (p)", 1, 10, 5)
d_param = st.sidebar.slider("Differencing Term (d)", 0, 2, 1)
q_param = st.sidebar.slider("MA Term (q)", 0, 10, 0)
forecast_horizon = st.sidebar.slider("Forecast Months", 1, 24, 12)

# Load data (60 months = 5 years)
data = load_data(initial_months=60)

# Display raw data
st.subheader("1. Historical Data")
st.line_chart(data)
st.write(f"Data spans from **{data.index.min().strftime('%Y-%m')}** to **{data.index.max().strftime('%Y-%m')}** ({len(data)} periods).")

# Run the forecast
st.subheader(f"2. Forecast for Next {forecast_horizon} Months")

# Use st.spinner to show progress while the model fits
with st.spinner(f'Fitting ARIMA({p_param}, {d_param}, {q_param}) model...'):
    forecast_series = run_arima_forecast(
        data, 
        order=(p_param, d_param, q_param), 
        forecast_steps=forecast_horizon
    )

# Combine historical and forecast data for plotting
plot_data = pd.concat([data['Value'], forecast_series])

# Create the final visualization
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(data.index, data['Value'], label='Historical Data', color='blue')
ax.plot(forecast_series.index, forecast_series.values, 
        label='ARIMA Forecast', color='red', linestyle='--')

ax.set_title(f'ARIMA({p_param}, {d_param}, {q_param}) Forecast')
ax.legend()
ax.grid(True, linestyle=':', alpha=0.6)
st.pyplot(fig) # Use st.pyplot() to display matplotlib figures

# Display the forecast table
st.subheader("3. Forecast Data Table")
st.dataframe(forecast_series.rename("Forecast Value").to_frame())