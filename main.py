import os
import tempfile

import altair as alt
import duckdb
import polars as pl
import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="Automated EDA Report Generator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Icon Definitions ---
TYPE_ICONS = {
    "Number": "🔢",
    "Categorical": "📊",
    "Date": "📅",
    "Text": "📝",
    "Unsupported": "❓",
}


# --- Caching Functions (Unchanged) ---
@st.cache_data
def convert_csv_to_parquet(_uploaded_file, csv_path):
    # ... (function is unchanged)
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".parquet") as tmp_parquet:
            parquet_path = tmp_parquet.name
        con = duckdb.connect(database=":memory:")
        query = f"COPY (SELECT * FROM read_csv_auto('{csv_path}')) TO '{parquet_path}' (FORMAT PARQUET);"
        con.execute(query)
        con.close()
        return parquet_path
    except Exception as e:
        st.error(f"Error converting CSV to Parquet with DuckDB: {e}")
        return None


@st.cache_data
def load_data(_uploaded_file, file_path):
    # ... (function is unchanged)
    try:
        return pl.read_parquet(file_path)
    except Exception as e:
        st.error(f"Error loading Parquet file with Polars: {e}")
        return None


# --- NEW AND IMPROVED COLUMN TYPING LOGIC ---
@st.cache_data
def determine_column_types(_df):
    """Analyzes the dataframe to determine a more nuanced type for each column for EDA."""
    column_types = {}
    total_rows = len(_df)
    if total_rows == 0:
        return {}

    for col_name in _df.columns:
        col = _df[col_name]
        col_type = col.dtype
        n_unique = col.n_unique()
        uniqueness_ratio = n_unique / total_rows if total_rows > 0 else 0

        # Default to unsupported
        eff_type = "Unsupported"

        if col_type in [pl.Boolean]:
            eff_type = "Categorical"
        elif str(col_type).startswith("Datetime"):
            eff_type = "Date"
        elif col_type.is_numeric():
            # Treat numeric columns with very few unique values as categorical
            if uniqueness_ratio < 0.05 and n_unique < 50:
                eff_type = "Categorical"
            else:
                eff_type = "Number"
        elif col_type in [pl.Utf8, pl.Categorical]:
            # --- The new, more sophisticated heuristic starts here ---
            # 1. Fast path for obvious high-cardinality text (like IDs)
            if uniqueness_ratio > 0.9:
                eff_type = "Text"
            # 2. Fast path for obvious low-cardinality categories
            elif n_unique < 25:
                eff_type = "Categorical"
            # 3. The nuanced check for "sparse" categories like postal codes
            else:
                # Calculate the median frequency of the values
                try:
                    median_count = col.value_counts()["count"].median()
                    # If half the unique values appear only once or twice, it's likely text
                    if median_count <= 2 and uniqueness_ratio > 0.01:
                        eff_type = "Text"
                    else:
                        eff_type = "Categorical"
                except pl.exceptions.ComputeError:
                    # Fallback for any issues
                    eff_type = "Text"

        column_types[col_name] = eff_type

    return column_types


# --- Analysis Functions (Unchanged) ---
def display_categorical_analysis(df, column, top_n, group_rare):
    # ... (function is unchanged)
    st.markdown("---")
    num_unique = df[column].n_unique()
    num_missing = df[column].is_null().sum()
    total_rows = len(df)
    col1, col2, col3 = st.columns(3)
    col1.metric("Unique Categories", f"{num_unique:,}")
    col2.metric("Missing Values", f"{num_missing:,} ({num_missing / total_rows:.2%})")
    try:
        mode = df[column].mode()[0]
        col3.metric("Most Frequent (Mode)", str(mode))
    except (pl.exceptions.ComputeError, IndexError):
        col3.metric("Most Frequent (Mode)", "N/A")
    st.markdown("##### Frequency Distribution")
    freq_df = df[column].value_counts().sort("count", descending=True)
    display_df = freq_df.clone()
    if group_rare and num_unique > top_n:
        top_categories = freq_df.head(top_n)[column].to_list()
        grouped_col_alias = f"{column}_grouped"
        display_df = (
            df.with_columns(
                pl.when(pl.col(column).is_in(top_categories))
                .then(pl.col(column).cast(pl.Utf8))
                .otherwise(pl.lit("Other"))
                .alias(grouped_col_alias)
            )[grouped_col_alias]
            .value_counts()
            .sort("count", descending=True)
        )
    chart_data = display_df.head(top_n + 1 if group_rare else top_n)
    category_col_name = chart_data.columns[0]
    chart = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X("count:Q", title="Count"),
            y=alt.Y(category_col_name, title="Category", sort="-x", type="nominal"),
            tooltip=[alt.Tooltip(category_col_name, title="Category"), alt.Tooltip("count", title="Count")],
        )
        .properties(title=f"Top {len(chart_data)} Categories")
        .interactive()
    )
    st.altair_chart(chart, use_container_width=True)
    with st.expander("View Frequency Table"):
        st.dataframe(display_df, width="stretch")


def display_datetime_analysis(df, column):
    # ... (function is unchanged)
    st.markdown("---")
    min_date, max_date = df[column].min(), df[column].max()
    num_missing = df[column].is_null().sum()
    total_rows = len(df)
    col1, col2, col3 = st.columns(3)
    col1.metric("Start Date", str(min_date.date()) if min_date else "N/A")
    col2.metric("End Date", str(max_date.date()) if max_date else "N/A")
    col3.metric("Missing Values", f"{num_missing:,} ({num_missing / total_rows:.2%})")
    time_series_df = (
        df.filter(pl.col(column).is_not_null())
        .sort(column)
        .group_by_dynamic(column, every="1d")
        .agg(pl.len().alias("count"))
    )
    ts_chart = (
        alt.Chart(time_series_df)
        .mark_line()
        .encode(
            x=alt.X(f"{column}:T", title="Date"),
            y=alt.Y("count:Q", title="Record Count"),
            tooltip=[alt.Tooltip(f"{column}:T", title="Date"), alt.Tooltip("count:Q", title="Count")],
        )
        .properties(title="Record Count Over Time")
        .interactive()
    )
    st.altair_chart(ts_chart, use_container_width=True)


def display_numerical_analysis(df, column):
    # ... (function is unchanged)
    st.markdown("---")
    stats = df.select(column).describe().to_pandas().set_index("statistic").T
    st.dataframe(stats, width="stretch")
    hist_chart = (
        alt.Chart(df.select(column).to_pandas())
        .mark_bar()
        .encode(
            alt.X(f"{column}:Q", bin=alt.Bin(maxbins=50), title=column),
            alt.Y("count()", title="Count"),
            tooltip=[alt.Tooltip(f"{column}:Q", bin=True), alt.Tooltip("count()")],
        )
        .properties(title=f"Histogram for {column}")
        .interactive()
    )
    st.altair_chart(hist_chart, use_container_width=True)


def display_text_analysis(df, column):
    # ... (function is unchanged)
    st.markdown("---")
    num_unique = df[column].n_unique()
    num_missing = df[column].is_null().sum()
    total_rows = len(df)
    col1, col2, col3 = st.columns(3)
    col1.metric("Unique Values", f"{num_unique:,}")
    col2.metric("Missing Values", f"{num_missing:,} ({num_missing / total_rows:.2%})")
    col3.metric("Uniqueness Ratio", f"{num_unique / total_rows:.2%}")
    st.markdown("##### Sample Unique Values")
    st.dataframe(df[column].unique().head(10).to_frame(), width="stretch")


# --- Main Application Logic ---
st.title("🤖 Automated EDA Report Generator")
st.markdown("Upload a **Parquet** or **CSV** file to generate a comprehensive Exploratory Data Analysis report.")

uploaded_file = st.file_uploader("Choose a file", type=["parquet", "csv"])

if uploaded_file:
    # ... (File handling logic is unchanged)
    temp_files_to_clean = []
    parquet_file_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            original_file_path = tmp_file.name
            temp_files_to_clean.append(original_file_path)
        if uploaded_file.name.endswith(".csv"):
            with st.spinner("⚡ Converting CSV to high-speed Parquet..."):
                parquet_file_path = convert_csv_to_parquet(uploaded_file, original_file_path)
            if parquet_file_path:
                st.success("CSV successfully converted to Parquet format.")
                temp_files_to_clean.append(parquet_file_path)
            else:
                st.stop()
        else:
            parquet_file_path = original_file_path

        df = load_data(uploaded_file, parquet_file_path)

        if df is not None:
            st.success(
                f"Successfully loaded `{uploaded_file.name}` with **{len(df):,}** rows and **{len(df.columns)}** columns."
            )
            column_types = determine_column_types(df)
            st.sidebar.header("Analysis Controls")
            st.sidebar.subheader("Categorical Analysis Options")
            top_n_slider = st.sidebar.slider("Number of top categories to show:", 5, 100, 15)
            group_rare_checkbox = st.sidebar.checkbox("Group rare categories into 'Other'", value=True)
            st.sidebar.header("Columns & Navigation")
            sidebar_placeholders = {col: st.sidebar.empty() for col in df.columns}

            if "analysis_run" not in st.session_state:
                st.session_state.analysis_run = False
            if st.button("🚀 Generate Full EDA Report", type="primary"):
                st.session_state.analysis_run = True
                st.session_state.completed_cols = []

            if st.session_state.analysis_run:
                st.header("Exploratory Data Analysis Report", divider="rainbow")
                for column in df.columns:
                    eff_type = column_types.get(column, "Unsupported")
                    icon = TYPE_ICONS.get(eff_type)

                    # --- SIDEBAR NAVIGATION UPDATE ---
                    # Update all placeholders in the sidebar to reflect the current state
                    for col_name, placeholder in sidebar_placeholders.items():
                        col_eff_type = column_types.get(col_name)
                        col_icon = TYPE_ICONS.get(col_eff_type)
                        link = f"[{col_icon} `{col_name}`](#{col_name})"  # Create the markdown link

                        if col_name == column:
                            placeholder.markdown(f"**{link}... ⏳**", unsafe_allow_html=True)
                        elif col_name in st.session_state.get("completed_cols", []):
                            placeholder.markdown(
                                f"<span style='color: #28a745;'>{link} ✅</span>", unsafe_allow_html=True
                            )
                        else:
                            placeholder.markdown(link, unsafe_allow_html=True)

                    with st.container(border=True):
                        # --- ANCHOR CREATION ---
                        # The anchor parameter creates the target for our sidebar links
                        st.subheader(f"{icon} Analysis for: `{column}`", anchor=column)

                        # ... (analysis display logic is unchanged)
                        if eff_type == "Categorical":
                            display_categorical_analysis(df, column, top_n_slider, group_rare_checkbox)
                        elif eff_type == "Date":
                            display_datetime_analysis(df, column)
                        elif eff_type == "Number":
                            display_numerical_analysis(df, column)
                        elif eff_type == "Text":
                            display_text_analysis(df, column)
                        else:
                            st.warning("This column type is not supported for analysis.")

                    st.session_state.completed_cols.append(column)
                    final_link = f"[{icon} `{column}`](#{column})"
                    sidebar_placeholders[column].markdown(
                        f"<span style='color: #28a745;'>{final_link} ✅</span>", unsafe_allow_html=True
                    )

                if len(st.session_state.completed_cols) == len(df.columns):
                    st.balloons()
            else:
                # Initial sidebar display with links before running analysis
                for col_name, placeholder in sidebar_placeholders.items():
                    col_eff_type = column_types.get(col_name)
                    col_icon = TYPE_ICONS.get(col_eff_type)
                    placeholder.markdown(f"[{col_icon} `{col_name}`](#{col_name})", unsafe_allow_html=True)
                st.info("Press the 'Generate' button to begin the analysis.")
    finally:
        # ... (cleanup is unchanged)
        for file_path in temp_files_to_clean:
            if os.path.exists(file_path):
                os.remove(file_path)
else:
    # ... (session state clearing is unchanged)
    if "analysis_run" in st.session_state:
        del st.session_state.analysis_run
    if "completed_cols" in st.session_state:
        del st.session_state.completed_cols
