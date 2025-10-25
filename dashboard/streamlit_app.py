"""
Streamlit Dashboard for LLM QnA API Load Testing Results
Real-time monitoring and analysis of API performance metrics
"""

import streamlit as st
import pandas as pd
import json
import time
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import numpy as np

# Page configuration
st.set_page_config(
    page_title="LLM QnA API Performance Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .error-card {
        background-color: #ffe6e6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff4444;
    }
    .success-card {
        background-color: #e6ffe6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #44ff44;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🧠 LLM QnA API Performance Dashboard</h1>', unsafe_allow_html=True)

# Sidebar configuration
st.sidebar.title("📋 Dashboard Controls")

# File selection
log_files = []
for file in os.listdir("load_tests"):
    if file.endswith(".jsonl"):
        log_files.append(file)

if not log_files:
    st.error("❌ No log files found in load_tests directory. Please run load tests first.")
    st.stop()

selected_file = st.sidebar.selectbox("Select Log File", log_files)
log_file_path = f"load_tests/{selected_file}"

# Auto-refresh option
auto_refresh = st.sidebar.checkbox("🔄 Auto-refresh (30s)", value=False)
if auto_refresh:
    time.sleep(30)
    st.rerun()

# Manual refresh button
if st.sidebar.button("🔄 Refresh Now"):
    st.rerun()

@st.cache_data(ttl=10)
def load_logs(file_path: str) -> pd.DataFrame:
    """Load and parse log data from JSONL file."""
    rows = []
    
    try:
        with open(file_path, "r") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    rows.append(data)
                except json.JSONDecodeError as e:
                    st.warning(f"Skipping invalid JSON on line {line_num}: {e}")
                    continue
    except FileNotFoundError:
        st.error(f"Log file not found: {file_path}")
        return pd.DataFrame()
    
    if not rows:
        st.warning("No valid log entries found.")
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    
    # Convert timestamp to datetime
    if 'timestamp' in df.columns:
        try:
            df['datetime'] = pd.to_datetime(df['timestamp'])
        except:
            # Fallback for different timestamp formats
            df['datetime'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    return df

# Load data
df = load_logs(log_file_path)

if df.empty:
    st.warning("📊 No data available. Please run load tests first.")
    st.stop()

# Calculate basic metrics
total_requests = len(df)
successful_requests = len(df[df['status'] == 200])
failed_requests = total_requests - successful_requests
error_rate = (failed_requests / total_requests * 100) if total_requests > 0 else 0

# Latency metrics
successful_df = df[df['status'] == 200]
if not successful_df.empty:
    avg_latency = successful_df['latency_ms'].mean()
    median_latency = successful_df['latency_ms'].median()
    p95_latency = successful_df['latency_ms'].quantile(0.95)
    p99_latency = successful_df['latency_ms'].quantile(0.99)
    min_latency = successful_df['latency_ms'].min()
    max_latency = successful_df['latency_ms'].max()
else:
    avg_latency = median_latency = p95_latency = p99_latency = min_latency = max_latency = 0

# Calculate RPS
if 'datetime' in df.columns and not df.empty:
    time_range = df['datetime'].max() - df['datetime'].min()
    total_seconds = time_range.total_seconds()
    rps = total_requests / total_seconds if total_seconds > 0 else 0
else:
    rps = 0

# Display metrics
st.subheader("📈 Key Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Requests",
        value=f"{total_requests:,}",
        delta=None
    )

with col2:
    st.metric(
        label="Success Rate",
        value=f"{100 - error_rate:.1f}%",
        delta=f"-{error_rate:.1f}%" if error_rate > 0 else None
    )

with col3:
    st.metric(
        label="Average RPS",
        value=f"{rps:.1f}",
        delta=None
    )

with col4:
    st.metric(
        label="Avg Latency",
        value=f"{avg_latency:.0f}ms",
        delta=None
    )

# Detailed metrics
st.subheader("⏱️ Latency Analysis")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Median", f"{median_latency:.0f}ms")

with col2:
    st.metric("95th Percentile", f"{p95_latency:.0f}ms")

with col3:
    st.metric("99th Percentile", f"{p99_latency:.0f}ms")

with col4:
    st.metric("Range", f"{min_latency:.0f}-{max_latency:.0f}ms")

# Charts section
st.subheader("📊 Performance Charts")

# Create tabs for different visualizations
tab1, tab2, tab3, tab4 = st.tabs(["RPS Over Time", "Latency Distribution", "Error Analysis", "Endpoint Breakdown"])

with tab1:
    st.subheader("Requests Per Second Over Time")
    
    if 'datetime' in df.columns and not df.empty:
        # Calculate RPS for each second
        df_secondly = df.set_index('datetime').resample('1S').size().reset_index()
        df_secondly.columns = ['timestamp', 'rps']
        
        fig_rps = px.line(
            df_secondly, 
            x='timestamp', 
            y='rps',
            title="RPS Over Time",
            labels={'rps': 'Requests Per Second', 'timestamp': 'Time'}
        )
        fig_rps.update_layout(height=400)
        st.plotly_chart(fig_rps, use_container_width=True)
    else:
        st.warning("No timestamp data available for RPS chart.")

with tab2:
    st.subheader("Latency Distribution")
    
    if not successful_df.empty:
        # Histogram of latencies
        fig_hist = px.histogram(
            successful_df,
            x='latency_ms',
            nbins=50,
            title="Latency Distribution",
            labels={'latency_ms': 'Latency (ms)', 'count': 'Frequency'}
        )
        fig_hist.update_layout(height=400)
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # Box plot
        fig_box = px.box(
            successful_df,
            y='latency_ms',
            title="Latency Box Plot",
            labels={'latency_ms': 'Latency (ms)'}
        )
        fig_box.update_layout(height=400)
        st.plotly_chart(fig_box, use_container_width=True)
    else:
        st.warning("No successful requests for latency analysis.")

with tab3:
    st.subheader("Error Analysis")
    
    if failed_requests > 0:
        # Error rate over time
        if 'datetime' in df.columns:
            df_errors = df[df['status'] != 200].copy()
            if not df_errors.empty:
                error_counts = df_errors.set_index('datetime').resample('10S').size().reset_index()
                error_counts.columns = ['timestamp', 'errors']
                
                fig_errors = px.line(
                    error_counts,
                    x='timestamp',
                    y='errors',
                    title="Errors Over Time (10-second intervals)",
                    labels={'errors': 'Error Count', 'timestamp': 'Time'}
                )
                fig_errors.update_layout(height=400)
                st.plotly_chart(fig_errors, use_container_width=True)
        
        # Error breakdown by status code
        error_breakdown = df[df['status'] != 200]['status'].value_counts()
        if not error_breakdown.empty:
            fig_pie = px.pie(
                values=error_breakdown.values,
                names=error_breakdown.index,
                title="Error Distribution by Status Code"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Recent errors table
        st.subheader("Recent Errors")
        recent_errors = df[df['status'] != 200].tail(20)
        if not recent_errors.empty:
            display_cols = ['datetime', 'request_id', 'status', 'latency_ms', 'error']
            available_cols = [col for col in display_cols if col in recent_errors.columns]
            st.dataframe(recent_errors[available_cols], use_container_width=True)
    else:
        st.success("🎉 No errors detected!")

with tab4:
    st.subheader("Endpoint Performance Breakdown")
    
    if 'endpoint' in df.columns:
        endpoint_stats = df.groupby('endpoint').agg({
            'latency_ms': ['count', 'mean', 'median', 'std'],
            'status': lambda x: (x == 200).sum() / len(x) * 100
        }).round(2)
        
        endpoint_stats.columns = ['Total Requests', 'Avg Latency (ms)', 'Median Latency (ms)', 'Std Dev (ms)', 'Success Rate (%)']
        endpoint_stats = endpoint_stats.reset_index()
        
        st.dataframe(endpoint_stats, use_container_width=True)
        
        # Endpoint comparison chart
        fig_endpoint = px.bar(
            endpoint_stats,
            x='endpoint',
            y='Avg Latency (ms)',
            title="Average Latency by Endpoint",
            labels={'endpoint': 'Endpoint', 'Avg Latency (ms)': 'Average Latency (ms)'}
        )
        fig_endpoint.update_layout(height=400)
        st.plotly_chart(fig_endpoint, use_container_width=True)
    else:
        st.warning("No endpoint information available.")

# Raw data section
st.subheader("📋 Raw Log Data")

# Show last 50 entries
st.write("Last 50 log entries:")
display_df = df.tail(50)
if 'datetime' in display_df.columns:
    display_df = display_df.sort_values('datetime', ascending=False)

st.dataframe(display_df, use_container_width=True)

# Download options
st.subheader("💾 Download Results")

col1, col2 = st.columns(2)

with col1:
    csv_data = df.to_csv(index=False)
    st.download_button(
        label="📥 Download CSV",
        data=csv_data,
        file_name=f"api_performance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

with col2:
    json_data = df.to_json(orient='records', indent=2)
    st.download_button(
        label="📥 Download JSON",
        data=json_data,
        file_name=f"api_performance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json"
    )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🧠 LLM QnA API Performance Dashboard | Built with Streamlit</p>
    <p>Last updated: {}</p>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")), unsafe_allow_html=True)
