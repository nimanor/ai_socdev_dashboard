# Study 2: AI Forecast Dashboard

# Import the necessary libraries.
import os # Handles file paths and locates CSV files.
import pandas as pd # For data manipulation, cleaning, and exporting data.
import numpy as np # For numerical operations.
from sklearn.linear_model import LinearRegression # Fits simple regression models for comparison.
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error # Calculates accuracy metrics.
import plotly.graph_objects as go # Creates interactive visualisations with Plotly.
import streamlit as st # Builds the interactive web dashboard.
from datetime import datetime # Adds timestamps to feedback submissions.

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
    st.set_page_config(page_title="Study 2: AI Forecast Dashboard", layout="wide") # Sets the page title and layout.

    # Participant Introduction and Information
    st.markdown("""
    ## Study 2: MSc Data Science Research Project  
    **AI-Driven Interactive Dashboard for Socioeconomic Development:  
    Visualising Trends, Predicting Outcomes, and Enhancing Data-Driven Decision-Making**

    ---

    Thank you for taking part in **Study 2** of this MSc Data Science research project.

    You have already provided written consent and received the Participant Information Sheet during Study 1.  
    This study builds upon the previous phase and aims to evaluate **AI-enhanced forecast dashboards** that visualise projected education indicators across developing countries.

    ---

    ### **Your Task**

    You will interact with three dashboard modes:

    1️. **Single View**: Review one country and one education indicator  
    2️. **Compare Countries**: Compare a single indicator across several countries  
    3️. **Compare Indicators**: Compare multiple indicators within one country  

    Each dashboard includes **AI-generated forecasts (Prophet)** showing projected future trends (2024–2028) and associated uncertainty regions.  
    After exploring each mode, please complete the embedded **feedback module** to rate the clarity, trustworthiness, usefulness, and engagement of the forecasts.

    You may submit feedback **up to three times**, once for each dashboard mode.

    ---

    ### **Important Notes!**

    - This is **not a test of your knowledge**, it is an evaluation of dashboard design and interpretability.  
    - Focus on how **clear, useful, and easy to interpret** the dashboard feels, rather than the specific data content.  
    - All responses are **anonymous** and used **solely for academic research**.  
    - This task should take approximately **10–15 minutes** to complete.

    ---

    Thank you once again for your time, insight, and contribution to this research.
    """)
    st.divider() # Adds a visual break between the introduction and the analysis section.
    # The divider signals the transition from participant instructions to the main dashboard workflow, guiding users as they proceed to interact with the visualisation and analysis features.

    # Dashboard Configuration and Data Loading
    st.title("Study 2: AI Forecast Dashboard") # Adds a clear title at the top of the app.
    st.caption("Orange shaded region = AI forecast (2024–2028)") # Explains the orange shading for the forecast period.

    df = load_data() # Load and prepare dataset.
    st.success(
        f"Data loaded successfully: {df['country'].nunique()} countries, "
        f"{df['indicator'].nunique()} indicators found."
    ) # Confirms to participants that the data is ready.

    # Sidebar Filter Controls.
    st.sidebar.header("Filter Options") # Adds a sidebar header to help participants navigate.
    mode = st.sidebar.radio("Select Mode", ["Single View", "Compare Countries", "Compare Indicators"]) # Radio button lets participants choose how they want to explore the data.

    # Mode 1: Single View enables focused exploration of a single indicator in a single country.
    if mode == "Single View": 
        country = st.sidebar.selectbox("Select Country", sorted(df["country"].unique())) # Dropdown lets you pick one country.
        indicator = st.sidebar.selectbox("Select Indicator", sorted(df["indicator"].unique())) # Dropdown to pick which education indicator to show.
        sub = df[(df["country"] == country) & (df["indicator"] == indicator)] # Filters the data based on your selections.

    # Mode 2: Compare Countries shows one indicator across multiple countries.
    elif mode == "Compare Countries": # Compares one indicator across several countries.
        indicator = st.sidebar.selectbox("Select Indicator", sorted(df["indicator"].unique())) # Pick which indicator to compare between countries
        countries = st.sidebar.multiselect( # Lets you select more than one country at a time.
            "Select Countries to Compare",
            sorted(df["country"].unique()),
            default=["Brazil", "Indonesia"] # Starts with Brazil and Indonesia selected as examples.
        )
        sub = df[(df["indicator"] == indicator) & (df["country"].isin(countries))]  # Filters the data for your chosen countries and indicator.

    # Mode 3: Compare Indicators compares multiple indicators for a single country.
    else: 
        country = st.sidebar.selectbox("Select Country", sorted(df["country"].unique())) # Select one country.
        indicators = st.sidebar.multiselect( # Allows selection of several indicators for the selected country.
            "Select Indicators to Compare",
            sorted(df["indicator"].unique()),
            default=["Primary Completion (%)", "Secondary Enrollment (%)"] # Starts with two indicators selected for easy comparison.
        )
        sub = df[(df["country"] == country) & (df["indicator"].isin(indicators))] # Filters the data for your chosen country and indicators.

    # If your selection doesn't return any data (for example, if some years are missing or the combination doesn't exist).
    if sub.empty:
        st.warning("No data available for the selected combination.") # Shows a warning if no data matches your selection.
        return # Stops here to avoid showing empty charts.
        
    st.subheader(f"Forecast Trends: {mode}") # Displays context-aware title for the visualisation mode.
    fig = go.Figure() # Initialise an empty Plotly figure container for all traces.

    # Single View Mode.
    if mode == "Single View":
        hist = sub[sub["type"] == "Historical"] # Filter for historical data.
        forecast = sub[sub["type"] == "Forecast"] # Filter for forecast data.

        fig.add_trace(go.Scatter(
            x=hist["year"], y=hist["y"],
            mode="lines", name="Historical",
            line=dict(color="#1f77b4", width=2)
        )) # Solid blue line for observed data.
        fig.add_trace(go.Scatter(
            x=forecast["year"], y=forecast["y"],
            mode="lines", name="Forecast",
            line=dict(color="#ff7f0e", dash="dot", width=2)
        )) # Dotted orange line for forecast.

    # Compare Countries Mode
    elif mode == "Compare Countries":
        for country, grp in sub.groupby("country"): # Loop through each country subset.
            hist = grp[grp["type"] == "Historical"] # Historical segment for the country.
            forecast = grp[grp["type"] == "Forecast"] # Forecasted segment.
            fig.add_trace(go.Scatter(
                x=hist["year"], y=hist["y"],
                mode="lines", name=f"{country} (Hist)",
                line=dict(width=2)
            )) # Solid line: observed trend per country.
            fig.add_trace(go.Scatter(
                x=forecast["year"], y=forecast["y"],
                mode="lines", name=f"{country} (Forecast)",
                line=dict(dash="dot", width=2)
            )) # Dotted line: forecast continuation for each country.

    # Compare Indicators Mode
    else: 
        for indicator, grp in sub.groupby("indicator"): # Loops through all indicators for the selected country.
            hist = grp[grp["type"] == "Historical"] # Historical segment for the country.
            forecast = grp[grp["type"] == "Forecast"] # Forecasted segment.
            fig.add_trace(go.Scatter(
                x=hist["year"], y=hist["y"],
                mode="lines", name=f"{indicator} (Hist)",
                line=dict(width=2)
            )) # Solid line: observed trend per country.
            fig.add_trace(go.Scatter(
                x=forecast["year"], y=forecast["y"],
                mode="lines", name=f"{indicator} (Forecast)",
                line=dict(dash="dot", width=2)
            )) # Dotted line: forecast continuation for each country.

    # Shade the forecast period (2024–2028) to visually distinguish future projections from historical data, thereby aiding interpretation of the model’s prediction interval.
    fig.add_vrect(x0=2023, x1=sub["year"].max(), fillcolor="orange", opacity=0.08, line_width=0) # Provides visual cue separating observed vs. predicted.
    fig.update_layout(
        title=f"{indicator if mode != 'Compare Indicators' else country}", # Dynamic figure title.
        yaxis_title="Value (%)", # Standardised vertical label.
        legend_title_text="", # Removes redundant legend title.
        showlegend=True,
        template="plotly_dark"
    ) # Apply dark theme and formatting.
    st.plotly_chart(fig, use_container_width=True) # Render chart interactively in streamlit container.

    # Accuracy Metrics (RMSE & MAPE)
    # For "Single View" mode, compute local model fit accuracy on historical data.
    if mode == "Single View":
        hist = sub[sub["year"] <= 2023] # Restrict to observed period only.
        if len(hist) > 3: # Requires at least four valid data points to compute regression.
            X, y = hist[["year"]], hist["y"] # Define predictor and target.
            lr = LinearRegression().fit(X, y) # Fit simple linear model as a human-understandable baseline.
            y_pred = lr.predict(X) # Predict fitted values.
            rmse = np.sqrt(mean_squared_error(y, y_pred)) # Root Mean Squared Error, shows overall deviation.
            mape = mean_absolute_percentage_error(y, y_pred) * 100 # Mean Absolute Percentage Error, relative accuracy.
            c1, c2 = st.columns(2) # Display metrics side by side for readability.
            c1.metric("RMSE (Prophet Baseline)", f"{rmse:.2f}") # Numerical display box for RMSE.
            c2.metric("MAPE (%)", f"{mape:.1f}%") # Display MAPE in percentage format.

    # Model Insights Panel.
    st.markdown("### Model Insights") # Section heading for interpretability section.
    toggle = st.radio("Select Insight Type:", ["Prophet Insight", "Simple Regression Insight"]) # Radio toggle to compare AI and baseline model.

    latest = sub[sub["year"] == sub["year"].max()] # Most recent forecast year.
    base = sub[sub["year"] == 2023] # Reference year for comparison.

    if not latest.empty and not base.empty:
        change = latest["y"].mean() - base["y"].mean() # Compute total change between baseline and forecast horizon.
        direction = "increase" if change > 0 else "decrease" # Qualitative indicator for easier reading.

        if toggle == "Prophet Insight": # Provides direct interpretation of Prophet model output.
            st.info(
                f"**Prophet Model:** By {int(latest["year"].iloc[0])}, "
                f"{country if mode != 'Compare Countries' else indicator} shows a "
                f"{direction} of {abs(change):.2f}% relative to 2023."
            ) # Generates contextualised, human-readable insight summary.
        else: # Offers simplified linear comparison to benchmark Prophet performance.
            hist = sub[sub["year"] <= 2023]
            if len(hist) > 3:
                lr = LinearRegression().fit(hist[["year"]], hist["y"]) # Refit linear model for slope analysis.
                slope = lr.coef_[0] # Represents mean annual percentage change.
                st.info(f"**Simple Regression:** Average annual change ≈ {slope:.2f}% per year.")

    # Transparency Panel
    with st.expander("Model and Data Transparency"): # Expandable section for methodological disclosure.
        st.write("**Forecast Parameters:** Prophet changepoints = 25, growth = linear, interval width = 0.8 (80%).") # Reveals Prophet config for reproducibility.
        st.dataframe(sub) # Display filtered dataset.

    st.download_button( # Provides export option for filtered dataset, supporting transparency and reproducibility.
        "Download Filtered Data Below", # Clear label prompting users to download the current filtered subset.
        data=sub.to_csv(index=False).encode(), # Converts the filtered DataFrame to CSV encoded bytes for download.
        file_name="study2_filtered_data.csv", # Assigns the export file a consistent, descriptive name.
        mime="text/csv" # Specifies MIME type so browsers treat it as a downloadable file.
    )

    # User Feedback Section
    st.markdown("## Study 2, User Evaluation: Forecast Interpretability") # Section heading for the feedback interface.
    st.markdown("""
    ### Instructions:
    Explore **all three modes** (Single View, Compare Countries, Compare Indicators)  
    then submit feedback for each mode once.
    """) # Provides clear, standardised guidance for consistent participant behaviour.

    col1, col2 = st.columns(2) # Create a Two-column layout for sliders.

    # Left column: perceptual dimensions (clarity and plausibility).
    with col1:
        clarity = st.slider( # Slider captures perceived clarity of the AI forecasts.
            "Clarity – How easy were the forecasts to understand?",
            1, 5, 3, 
            help="1 = Very unclear  |  5 = Extremely clear" # Tooltip reinforces scale consistency.
        )
        trust = st.slider( # Slider measures the perceived realism or plausibility of the projection.
            "Plausibility – How plausible or realistic did the projected trend appear based on the historical data?",
            1, 5, 3,
            help="1 = Highly Implausible  |  5 = Highly plausible"
        )

    # Right column: practical and affective dimensions (usefulness and engagement).
    with col2:
        usefulness = st.slider(
            "Usefulness – How useful were the insights for understanding the data?",
            1, 5, 3,
            help="1 = Not useful  |  5 = Very useful"
        )
        interest = st.slider(
            "Engagement – How visually engaging was the dashboard?",
            1, 5, 3,
            help="1 = Boring  |  5 = Very engaging"
        )

    # Open text area for qualitative insights, suggestions, or comments.
    comments = st.text_area("Additional written feedback:") # Encourages richer feedback on interpretation and experience.

    # When the participant submits their evaluation.
    if st.button("Submit Feedback for This Mode"): # Creates an interactive submission button.
        feedback = pd.DataFrame([{ # Stores responses in tabular form for traceability.
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), # Timestamps each submission, useful for sequencing.
            "mode": mode, # Records which dashboard mode the feedback corresponds to.
            "clarity": clarity, # Quantitative feedback on interpretability and plausibility.
            "trust": trust, 
            "usefulness": usefulness, # Measures practical utility and visual appeal.
            "interest": interest,
            "comments": comments # Captures any written responses for thematic analysis.
        }])
        feedback.to_csv("study2_feedback.csv", mode="a", index=False, header=False) # Saves feedback locally for later aggregation and analysis.
        st.success(f"Feedback for **{mode}** recorded, thank you!") # Visual confirmation message for participant assurance.

# Admin / Researcher Tools (Password-Protected)
with st.expander("Admin / Researcher Tools (password required)"): # Collapsible panel to restrict administrative access.
    st.caption("This section is restricted to the researcher.")

    password = st.text_input("Enter admin password:", type="password") # Secure password entry field.
    ADMIN_PASSWORD = "socdev2025" # Static admin key, not deployed in production.

    if password == ADMIN_PASSWORD: # If authentication is correct:
        st.success("Access granted – researcher tools unlocked.") # Displays access confirmation.
        if os.path.exists("study2_feedback.csv"): # Checks if any feedback submission exists.
            with open("study2_feedback.csv", "rb") as f: # Opens feedback firle in binary read mode for download.
                st.download_button( # Allows exporting full feedback CSV.
                    label="Download All Feedback (CSV)",
                    data=f,
                    file_name="study2_feedback.csv",
                    mime="text/csv"
                )
            feedback_df = pd.read_csv(
                "study2_feedback.csv",
                names=["timestamp", "mode", "clarity", "trust", "usefulness", "interest", "comments"]
            ) # Loads feedback file for preview to monitor real-time submissions.
            st.write("Latest Submissions:") # Label for researcher interface.
            st.dataframe(feedback_df.tail(5)) # Displays last five responses for ongoing study monitoring.
        else:
            st.info("No feedback submissions yet.") # Message displayed when file exists but no data yet recorded.
    elif password: # Handles incorrect password entry attempts.
        st.error("Incorrect password.") # Security feedback.
    else:
        st.info("Enter password to access researcher tools.") # Default message shown when field left blank.

# Run the Dashboard.
if __name__ == "__main__": # Ensures streamlit runs the app only when script is executed directly.
    main() # Call the main function to launch the dashboard.