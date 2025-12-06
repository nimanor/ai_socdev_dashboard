# Study 3: AI Forecast Dashboard

# Import the necessary libraries.
import os # Handles file paths and locates CSV files.
import pandas as pd # For data manipulation, cleaning, and exporting data.
import numpy as np # For numerical operations.
from sklearn.linear_model import LinearRegression # Fits simple regression models for comparison.
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error # Calculates accuracy metrics.
import plotly.graph_objects as go # Creates interactive visualisations with Plotly.
import streamlit as st # Builds the interactive web dashboard.

# Load Data Function.
@st.cache_data # Caches the data so the CSV file isn't reloaded on every refresh.
def load_data(): # Check if the file exists.
    csv_path = os.path.join(os.path.dirname(__file__), "education_forecasts.csv") # Sets the path to the forecast data.
    if not os.path.exists(csv_path): # Ensures that the data is present before loading.
        st.error("File not found. Please place 'education_forecasts.csv' in the same folder as this app.") # Shows a clear error if the file is missing.
        st.stop() # Stop the app if the file is missing.

    df = pd.read_csv(csv_path) # Loads the dataset into a pandas DataFrame.
    if df.empty: # Checks if the dataset is empty to avoid errors.
        st.error("CSV file found but contains no rows.")
        st.stop()
        
    required = {"country", "indicator", "year", "yhat"} # Lists the required columns for Prophet.
    if not required.issubset(df.columns): # Ensures that the data has the right columns for the app.
        st.error(f"CSV missing required columns: {required}")
        st.stop()

    df = df.dropna(subset=["country", "indicator", "year", "yhat"]) # Remove incomplete rows to keep plots accurate.
    df.rename(columns={"yhat": "y"}, inplace=True) # Renames the Prophet output column for better readability.
    df["type"] = df["year"].apply(lambda x: "Forecast" if x > 2023 else "Historical") # Labels each data point as forecast or historical.
    df["year"] = df["year"].astype(int) # Converts years to integers for filtering and plotting.
    return df # Returns the cleaned and structured dataset.

# Main Dashboard Function.
def main(): # Launches the Study 2 AI Forecast Dashboard, setting up the interface, loading data, displaying forecasts, collecting participant feedback, and enabling researcher administration tools.
    st.set_page_config(page_title="Study 3: AI Forecast Dashboard", layout="wide") # Sets title and page layout.
    # Participant Introduction and Information.
    st.markdown("""
    ## **Study 3: MSc Data Science Research Project**  
    **AI-Driven Interactive Dashboard for Socioeconomic Development:**  
    *Validating Usability, Interpretability, and Trust in Dashboard v3*

    ---

    Thank you for taking part in **Study 3**, the final stage of this MSc Data Science research project.

    This phase builds on your feedback from **Study 1 (visual design)** and **Study 2 (AI forecast interpretability)**.  
    The purpose of Study 3 is to evaluate the **refined dashboard (v3)**, which incorporates:

    - **Dual User Modes** (Decision Mode & Exploration Mode)  
    - **Transparency features** explaining the model and data  
    - **Enhanced layout and colour design** based on user feedback  

    Your evaluation of Dashboard v3 will help validate the **Human-Centred AI Design Framework** developed in this research.

    ---

    ### **Your Task**

    In this study, you will explore:

    1. **Decision Mode**  
      A simplified, policy-focused view for rapid interpretation of a single indicator.

    2. **Exploration Mode**  
      A comparative, analyst-oriented environment for cross-country or multi-indicator analysis.

    After interacting with both modes, you will complete the **System Usability Scale (SUS)** questionnaire.  
    The SUS provides a standardised usability score (0–100) and is widely used in HCI and UX research.

    ---

    ### **Important Notes!**

    - This is **not a test of your knowledge**, it is an evaluation of dashboard design and interpretability.  
    - Focus on how **clear, useful, and easy to interpret** the dashboard feels, rather than the specific data content.  
    - All responses are **anonymous** and used **solely for academic research**.  
    - This task should take approximately **10–15 minutes** to complete.

    ---

    Thank you again for contributing to the final validation of this research.
    """)

    st.title("Study 3: AI Forecast Dashboard") # Adds the main title of Study 3.
    st.caption("Study 3: Final Dashboard") # Adds a concise subtitle identifying this as the final Study 3 dashboard.
    st.divider() # Adds a visual break before loading data and modes.

    df = load_data() # Loads and prepares dataset.
    st.success(
        f"Data loaded:{df['country'].nunique()} countries, "
        f"{df['indicator'].nunique()} indicators found."
    ) # Confirms successful data load and number of unique groups.

    # Tabs: Decision vs Exploration.
    tab1, tab2 = st.tabs(["Decision Mode (Single View)", "Exploration Mode"]) # Creates two separate interaction modes for final evaluation.

    # Decision Mode (Single View).
    with tab1:
        st.subheader("Decision Mode – Focused Single Indicator Forecast") # Title for focused analysis interface.
        country = st.selectbox("Select Country", sorted(df["country"].unique()), key="decision_country") # Dropdown for country selection.
        indicator = st.selectbox("Select Indicator", sorted(df["indicator"].unique()), key="decision_indicator") # Dropdown for indicator selection.
        sub = df[(df["country"] == country) & (df["indicator"] == indicator)] # Filters dataset to chosen pair.

        st.caption("Forecasts generated using Prophet (2000–2023 training, linear growth, 80% interval).") # Brief methodological note.

        fig = go.Figure() # Initialises empty Plotly figure container.
        hist = sub[sub["type"] == "Historical"] # Extracts the historical data.
        forecast = sub[sub["type"] == "Forecast"] # Extracts forecasted data.

        fig.add_trace(go.Scatter(
            x=hist["year"], y=hist["y"], mode="lines",
            name="Historical", line=dict(color="#1f77b4", width=2)
        )) # Solid blue line for observed data.
        fig.add_trace(go.Scatter(
            x=forecast["year"], y=forecast["y"], mode="lines",
            name="Forecast", line=dict(color="#ff7f0e", dash="dot", width=2)
        )) # Dotted orange line for forecast.
        
        fig.add_vrect(x0=2023, x1=sub["year"].max(), fillcolor="orange", opacity=0.08, line_width=0) # Highlights forecast horizon with orange shading.
        
        fig.update_layout(
            title=f"{indicator} – {country}", # Dynamic title reflecting selections.
            yaxis_title="Value (%)", # Standard axis label.
            legend_title_text="", # Removes unnecessary legend title.
            template="plotly_white" # Applies clean white theme.
        )
        st.plotly_chart(fig, width="stretch") # Displays the figure in the app container.

        # Trust Cues.
        with st.sidebar: # Adds trust cues to the sidebar for consistent visibility.
            st.header("Forecast Trust Cues (RMSE & MAPE)") # Section heading for interpretability metrics.
            st.caption("These show forecast accuracy based on historical fit:") # Explanation of the metrics.
            st.caption(
                "- RMSE = Average error (in data units) – lower = better.\n"
                "- MAPE = Average percentage error – lower = better."
            ) # Explains the meaning of accuracy metrics.

        hist = sub[sub["year"] <= 2023] # Selects only observed data for baseline accuracy.
        if len(hist) > 3: # Ensures sufficient data for regression-based accuracy estimation.
            X, y = hist[["year"]], hist["y"] # Prepares regression inputs.
            lr = LinearRegression().fit(X, y) # Fits simple linear model.
            y_pred = lr.predict(X) # Predicts values for accuracy comparison.
            rmse = np.sqrt(mean_squared_error(y, y_pred)) # Computes RMSE.
            mape = mean_absolute_percentage_error(y, y_pred) * 100 # Computes MAPE.
            c1, c2 = st.columns(2) # Two-column layout for metric display.
            c1.metric("RMSE (Prophet Baseline)", f"{rmse:.2f}") # Displays RMSE.
            c2.metric("MAPE (%)", f"{mape:.1f}%") # Displays MAPE.

    # Exploration Mode (Compare Countries or Indicators).
    with tab2:
        st.subheader("Exploration Mode: Cross-Country or Multi-Indicator Analysis") # Title for comparative analytics environment.
        
        mode = st.radio(
            "Choose Exploration Type",
            ["Compare Countries", "Compare Indicators"],
            key="exploration_mode"
        ) # Radio switch determining grouping logic.

        if mode == "Compare Countries":
            indicator = st.selectbox(
                "Select Indicator", sorted(df["indicator"].unique()),
                key="compare_countries_indicator"
            ) # Choose an indicator for comparing countries.
            countries = st.multiselect(
                "Select Countries",
                sorted(df["country"].unique()),
                default=["Brazil", "Indonesia"],
                key="compare_countries_list"
            ) # Select multiple countries to compare.
            sub = df[(df["indicator"] == indicator) & (df["country"].isin(countries))] # Filters data to the selected indicator and countries.
        else:
            country = st.selectbox(
                "Select Country", sorted(df["country"].unique()),
                key="compare_indicators_country"
            ) # Choose a country.
            indicators = st.multiselect(
                "Select Indicators", sorted(df["indicator"].unique()),
                default=["Primary Completion (%)", "Secondary Enrollment (%)"],
                key="compare_indicators_list"
            ) # Select multiple indicators to compare.
            sub = df[(df["country"] == country) & (df["indicator"].isin(indicators))] # Filters dataset to selected country and indicators.

        st.caption("Forecasts generated using Prophet (2000–2023 training window, 80% confidence interval).") # Note on the method used.

        if sub.empty:
            st.warning("⚠No data for selected combination.") # Displays warning for invalid combinations.
        else:
            fig = go.Figure() # New figure for comparative analysis.
            group_field = "country" if mode == "Compare Countries" else "indicator" # Determines grouping logic dynamically.

            for name, grp in sub.groupby(group_field):
                hist = grp[grp["type"] == "Historical"] # Observed segment.
                forecast = grp[grp["type"] == "Forecast"] # Forecast segment.
                fig.add_trace(go.Scatter(
                    x=hist["year"], y=hist["y"], mode="lines",
                    name=f"{name} (Hist)", line=dict(width=2)
                )) # Solid historical trend.
                fig.add_trace(go.Scatter(
                    x=forecast["year"], y=forecast["y"], mode="lines",
                    name=f"{name} (Forecast)", line=dict(dash="dot", width=2)
                )) # Dotted forecast trend.

            fig.add_vrect(x0=2023, x1=sub["year"].max(), fillcolor="orange", opacity=0.08, line_width=0) # Forecast shading.
            
            fig.update_layout(
                title=f"{indicator if mode=='Compare Countries' else country}", # Dynamic chart title.
                yaxis_title="Value (%)", # Standard label.
                legend_title_text="", # Removes redundant legend title.
                template="plotly_white", # Clean theme.
                legend=dict(orientation="h", y=-0.2) # Moves legend below chart for clarity.
            )
            st.plotly_chart(fig, width="stretch") # Shows the comparison chart.

    # Transparency Panel.
    with st.expander("Model & Data Transparency"):
        st.markdown("""
        **Forecast Model:** Facebook Prophet (v1.2)**  
        **Changepoints:** 25 | **Growth:** Linear | **Interval Width:** 0.8 (80%)  
        **Data Source:** World Bank WDI (2000–2023)
        """) # Provides methodological transparency for reproducibility.
        st.dataframe(df.head()) # Shows a preview of the underlying dataset.

    # SUS Evaluation Link.
    st.divider() # Adds a clear seperation before evaluation section.
    st.markdown("## Final Evaluation – System Usability Scale (SUS)") # Heading for the final assessment stage.
    st.write(
        "Please take 2–3 minutes to complete the final evaluation survey below. "
        "Your responses will help validate the usability and trustworthiness of Dashboard v3."
    ) # Instructions for participants.
    st.link_button(
        "Open SUS Evaluation Form",
        "https://docs.google.com/forms/d/e/1FAIpQLSc-wMRFIvSgxeSF5ajAE5I-44-86n0LneQdjh90DX8oScZ5dQ/viewform?usp=publish-editor",
    ) # Directs users to SUS evaluation.

# Run the Dashboard.
if __name__ == "__main__": # Ensures streamlit runs the app only when script is executed directly.
    main() # Call the main function to launch the dashboard.
