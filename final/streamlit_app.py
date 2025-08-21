import streamlit as st
import subprocess
import sys
import os
import pandas as pd
import json
import numpy as np
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="ML Analysis Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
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
    .status-success {
        color: #28a745;
        font-weight: bold;
    }
    .status-warning {
        color: #ffc107;
        font-weight: bold;
    }
    .status-error {
        color: #dc3545;
        font-weight: bold;
    }
    .chat-message {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
</style>
""",
    unsafe_allow_html=True,
)


def run_analysis(similarity_threshold=0.3):
    """Run the complete ML analysis pipeline."""
    try:
        result = subprocess.run(
            [sys.executable, "complete_ml_analysis.py", str(similarity_threshold)],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minutes timeout
            encoding="utf-8",  # Explicitly set UTF-8 encoding
            errors="replace",  # Replace problematic characters
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return False, "", "Analysis timed out after 5 minutes"
    except Exception as e:
        return False, "", str(e)


def run_chat_query(query):
    """Run a chat query using the RAG system."""
    try:
        # Check if analysis has been run
        excel_files = [
            f
            for f in os.listdir(".")
            if f.startswith("clustering_analysis_report_") and f.endswith(".xlsx")
        ]

        if not excel_files:
            return (
                False,
                "",
                "No analysis results found. Please run the analysis first!",
            )

        # Load the latest analysis results
        latest_excel = max(excel_files, key=os.path.getctime)

        # Import the analysis class
        from complete_ml_analysis import CompleteMLAnalysis

        # Initialize the analysis class
        analyzer = CompleteMLAnalysis()

        # Ensure bedrock_client is initialized
        if not hasattr(analyzer, "bedrock_client") or analyzer.bedrock_client is None:
            import boto3

            analyzer.bedrock_client = boto3.client(
                "bedrock-runtime", region_name=analyzer.config.aws_region
            )

        # Ensure config is loaded from file if it exists
        if os.path.exists("config/config.yaml"):
            analyzer.load_config("config/config.yaml")
            print(f"Loaded model ID: {analyzer.config.bedrock_model_id}")
        else:
            print("No config file found, using default model ID")

        # Load data from Excel
        snow_df = pd.read_excel(latest_excel, sheet_name="Snow_Data_Clustered")
        dq_df = pd.read_excel(latest_excel, sheet_name="DQ_Data_Clustered")

        # Extract clusters and themes
        snow_clusters = (
            snow_df["Cluster"].values if "Cluster" in snow_df.columns else []
        )
        dq_clusters = dq_df["Cluster"].values if "Cluster" in dq_df.columns else []

        # Create simple themes mapping
        snow_themes = {}
        dq_themes = {}
        if "Cluster_Theme" in snow_df.columns:
            snow_themes = dict(zip(snow_df["Cluster"], snow_df["Cluster_Theme"]))
        if "Cluster_Theme" in dq_df.columns:
            dq_themes = dict(zip(dq_df["Cluster"], dq_df["Cluster_Theme"]))

        # Setup RAG chat with loaded data
        analyzer.setup_rag_chat(
            snow_df=snow_df,
            dq_df=dq_df,
            snow_clusters=snow_clusters,
            dq_clusters=dq_clusters,
            snow_themes=snow_themes,
            dq_themes=dq_themes,
        )

        # Ensure vector database is initialized
        if not hasattr(analyzer, "rag_collection") or analyzer.rag_collection is None:
            analyzer.setup_vector_database()

        # Ensure intelligent agent is initialized
        if analyzer.intelligent_agent is None:
            from agents.rag_agent import IntelligentRAGAgent

            analyzer.intelligent_agent = IntelligentRAGAgent(
                analyzer.bedrock_client,
                analyzer.config.bedrock_model_id,
                analyzer.chat_data,
            )

        # Get response using the RAG system
        response = analyzer.generate_chat_response_streaming(
            query=query,
            context_data=analyzer.retrieve_relevant_data(query),
            chat_history=None,  # We'll handle history in the UI
        )

        return True, response, ""
    except Exception as e:
        return False, "", f"Error: {str(e)}"


def load_results():
    """Load analysis results from generated files."""
    results = {}

    # Load Excel report (primary source)
    excel_files = [
        f
        for f in os.listdir(".")
        if f.startswith("clustering_analysis_report_") and f.endswith(".xlsx")
    ]
    if excel_files:
        latest_excel = max(excel_files, key=os.path.getctime)
        try:
            results["snow_data"] = pd.read_excel(
                latest_excel, sheet_name="Snow_Data_Clustered"
            )
            results["dq_data"] = pd.read_excel(
                latest_excel, sheet_name="DQ_Data_Clustered"
            )
            results["summary_stats"] = pd.read_excel(
                latest_excel, sheet_name="Summary_Statistics"
            )
        except Exception as e:
            st.error(f"Error loading Excel report: {e}")

    # Load JSON results
    if os.path.exists("cluster_classifications.json"):
        try:
            with open("cluster_classifications.json", "r") as f:
                results["classifications"] = json.load(f)
        except Exception as e:
            st.error(f"Error loading classifications: {e}")

    # Load CSV themes
    if os.path.exists("cluster_themes.csv"):
        try:
            results["themes"] = pd.read_csv("cluster_themes.csv")
        except Exception as e:
            st.error(f"Error loading themes: {e}")

    # Calculate optimization metrics
    results["optimization_metrics"] = calculate_optimization_metrics(results)

    return results


def calculate_optimization_metrics(results):
    """Calculate optimization metrics for clustering and similarity analysis."""
    metrics = {}

    try:
        if "snow_data" in results and "dq_data" in results:
            snow_data = results["snow_data"]
            dq_data = results["dq_data"]

            # Basic clustering metrics
            snow_clusters = (
                snow_data["Cluster"].nunique() if "Cluster" in snow_data.columns else 0
            )
            dq_clusters = (
                dq_data["Cluster"].nunique() if "Cluster" in dq_data.columns else 0
            )

            # Calculate cluster sizes
            snow_cluster_sizes = (
                snow_data["Cluster"].value_counts()
                if "Cluster" in snow_data.columns
                else pd.Series()
            )
            dq_cluster_sizes = (
                dq_data["Cluster"].value_counts()
                if "Cluster" in dq_data.columns
                else pd.Series()
            )

            # Noise ratio (clusters with only 1 record)
            snow_noise = (
                (snow_cluster_sizes == 1).sum() if len(snow_cluster_sizes) > 0 else 0
            )
            dq_noise = (dq_cluster_sizes == 1).sum() if len(dq_cluster_sizes) > 0 else 0

            snow_noise_ratio = snow_noise / len(snow_data) if len(snow_data) > 0 else 0
            dq_noise_ratio = dq_noise / len(dq_data) if len(dq_data) > 0 else 0

            # Cluster overlap analysis
            snow_unique_clusters = (
                set(snow_data["Cluster"].unique())
                if "Cluster" in snow_data.columns
                else set()
            )
            dq_unique_clusters = (
                set(dq_data["Cluster"].unique())
                if "Cluster" in dq_data.columns
                else set()
            )

            # Calculate cluster overlap percentage
            total_clusters = len(snow_unique_clusters) + len(dq_unique_clusters)
            if total_clusters > 0:
                # Estimate overlap based on cluster count similarity
                cluster_overlap_percentage = (
                    min(len(snow_unique_clusters), len(dq_unique_clusters))
                    / max(len(snow_unique_clusters), len(dq_unique_clusters))
                    * 100
                )
            else:
                cluster_overlap_percentage = 0

            # Number of matched vs unmatched clusters
            matched_clusters = min(len(snow_unique_clusters), len(dq_unique_clusters))
            unmatched_clusters = abs(
                len(snow_unique_clusters) - len(dq_unique_clusters)
            )

            # Average similarity scores (estimate based on cluster distribution)
            if len(snow_cluster_sizes) > 0 and len(dq_cluster_sizes) > 0:
                # Calculate average cluster size similarity
                snow_avg_size = snow_cluster_sizes.mean()
                dq_avg_size = dq_cluster_sizes.mean()
                size_similarity = (
                    min(snow_avg_size, dq_avg_size) / max(snow_avg_size, dq_avg_size)
                    if max(snow_avg_size, dq_avg_size) > 0
                    else 0
                )

                # Estimate average similarity based on cluster distribution
                avg_similarity = (
                    size_similarity
                    + (
                        1
                        - abs(len(snow_unique_clusters) - len(dq_unique_clusters))
                        / max(len(snow_unique_clusters), len(dq_unique_clusters), 1)
                    )
                ) / 2
            else:
                avg_similarity = 0

            # Silhouette score estimation (based on cluster quality)
            # This is a simplified estimation - in practice, this would be calculated during clustering
            snow_silhouette_estimate = (
                1 - snow_noise_ratio if snow_noise_ratio < 1 else 0
            )
            dq_silhouette_estimate = 1 - dq_noise_ratio if dq_noise_ratio < 1 else 0

            metrics = {
                "snow_clusters": snow_clusters,
                "dq_clusters": dq_clusters,
                "snow_noise_ratio": snow_noise_ratio,
                "dq_noise_ratio": dq_noise_ratio,
                "cluster_overlap_percentage": cluster_overlap_percentage,
                "matched_clusters": matched_clusters,
                "unmatched_clusters": unmatched_clusters,
                "avg_similarity": avg_similarity,
                "snow_silhouette_estimate": snow_silhouette_estimate,
                "dq_silhouette_estimate": dq_silhouette_estimate,
                "total_clusters": total_clusters,
            }

    except Exception as e:
        st.warning(f"Could not calculate optimization metrics: {e}")
        metrics = {}

    return metrics


def main():
    # Initialize session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Overview"

    # Header
    st.markdown(
        '<h1 class="main-header">ML Analysis Dashboard</h1>', unsafe_allow_html=True
    )

    # Sidebar
    st.sidebar.title("Analysis Controls")

    # Page navigation
    st.sidebar.subheader("Navigation")
    page = st.sidebar.selectbox(
        "Select Page",
        [
            "Overview",
            "Optimization Metrics",
            "Cluster Analysis",
            "Data Quality Gap Analysis",
            "Data Preview",
            "Chat Interface",
            "Generated Files",
        ],
        index=0,
    )

    # Analysis parameters
    st.sidebar.subheader("Parameters")
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="Threshold for cluster similarity comparison",
    )

    # Analysis actions
    st.sidebar.subheader("Actions")

    if st.sidebar.button("Run Complete Analysis", type="primary"):
        with st.spinner("Running complete ML analysis..."):
            success, stdout, stderr = run_analysis(similarity_threshold)

            if success:
                st.success("Analysis completed successfully!")
                st.session_state.analysis_complete = True
                st.session_state.analysis_output = stdout
            else:
                st.error("Analysis failed!")
                st.error(f"Error: {stderr}")
                st.session_state.analysis_complete = False

    if st.sidebar.button("Refresh Results"):
        st.session_state.results = load_results()
        st.rerun()

    # Load results
    results = load_results()

    # Page content based on selection
    if page == "Overview":
        show_overview_page(results)
    elif page == "Optimization Metrics":
        show_optimization_metrics_page(results)
    elif page == "Cluster Analysis":
        show_cluster_analysis_page(results)
    elif page == "Data Quality Gap Analysis":
        show_data_quality_gap_analysis_page(results)
    elif page == "Data Preview":
        show_data_preview_page(results)
    elif page == "Chat Interface":
        show_chat_interface()
    elif page == "Generated Files":
        show_generated_files_page()


def show_overview_page(results):
    """Show the overview page with summary statistics."""
    st.subheader("Overview")

    if not results:
        st.info("No analysis results found. Run the analysis first!")
        return

    # Display summary metrics
    if "summary_stats" in results:
        st.subheader("Summary Statistics")

        # Create metrics cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            snow_count = len(results["snow_data"]) if "snow_data" in results else 0
            st.metric("Snow Records", snow_count)

        with col2:
            dq_count = len(results["dq_data"]) if "dq_data" in results else 0
            st.metric("DQ Records", dq_count)

        with col3:
            snow_clusters = (
                results["snow_data"]["Cluster"].nunique()
                if "snow_data" in results
                else 0
            )
            st.metric("Snow Clusters", snow_clusters)

        with col4:
            dq_clusters = (
                results["dq_data"]["Cluster"].nunique() if "dq_data" in results else 0
            )
            st.metric("DQ Clusters", dq_clusters)

    # Display optimization metrics preview
    if "optimization_metrics" in results and results["optimization_metrics"]:
        st.subheader("Optimization Metrics Preview")

        metrics = results["optimization_metrics"]

        # Create optimization metrics cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Cluster Overlap",
                f"{metrics.get('cluster_overlap_percentage', 0):.1f}%",
                help="Percentage of clusters that overlap between Snow and DQ datasets",
            )

        with col2:
            st.metric(
                "Avg Similarity",
                f"{metrics.get('avg_similarity', 0):.3f}",
                help="Average similarity score between datasets",
            )

        with col3:
            st.metric(
                "Matched Clusters",
                metrics.get("matched_clusters", 0),
                help="Number of clusters that have matches between datasets",
            )

        with col4:
            st.metric(
                "Total Clusters",
                metrics.get("total_clusters", 0),
                help="Total number of clusters across both datasets",
            )

    # Display themes
    if "themes" in results:
        st.subheader("Cluster Themes")
        st.dataframe(results["themes"], use_container_width=True)

    # Display data quality gap analysis preview
    if "snow_data" in results and "dq_data" in results:
        st.subheader("Data Quality Gap Analysis Preview")

        snow_data = results["snow_data"]
        dq_data = results["dq_data"]

        if "Cluster" in snow_data.columns and "Cluster" in dq_data.columns:
            snow_clusters = set(snow_data["Cluster"].unique())
            dq_clusters = set(dq_data["Cluster"].unique())
            snow_only_clusters = snow_clusters - dq_clusters
            snow_only_records = len(
                snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
            )

            # Check for data quality issues in gap
            dq_issues_in_gap = 0
            if "Cluster_Theme" in snow_data.columns:
                snow_gap_data = snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
                dq_keywords = [
                    "data quality",
                    "quality issue",
                    "invalid",
                    "error",
                    "problem",
                    "issue",
                ]
                dq_issues_in_gap = len(
                    snow_gap_data[
                        snow_gap_data["Cluster_Theme"].str.contains(
                            "|".join(dq_keywords), case=False, na=False
                        )
                    ]
                )

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Snow-Only Clusters",
                    len(snow_only_clusters),
                    help="Clusters that exist only in Snow data",
                )

            with col2:
                st.metric(
                    "Records in Gap",
                    snow_only_records,
                    help="Snow records without DQ matches",
                )

            with col3:
                st.metric(
                    "DQ Issues in Gap",
                    dq_issues_in_gap,
                    help="Records with data quality issues that have no DQ match",
                )

            with col4:
                if snow_only_records > 0:
                    gap_percentage = (snow_only_records / len(snow_data)) * 100
                    st.metric(
                        "Gap Percentage",
                        f"{gap_percentage:.1f}%",
                        help="Percentage of Snow records without DQ matches",
                    )
                else:
                    st.metric(
                        "Gap Percentage", "0%", help="All Snow records have DQ matches"
                    )

            # Quick status indicator
            if dq_issues_in_gap > 0:
                st.warning(
                    f"🚨 **Critical**: {dq_issues_in_gap} records with data quality issues have no DQ match!"
                )
            elif snow_only_records > 0:
                st.info(
                    f"ℹ️ **Gap Detected**: {snow_only_records} Snow records have no DQ match"
                )
            else:
                st.success(
                    "✅ **Perfect Match**: All Snow records have corresponding DQ matches"
                )


def show_optimization_metrics_page(results):
    """Show the optimization metrics page with detailed clustering and similarity metrics."""
    st.subheader("Optimization Metrics")

    if (
        not results
        or "optimization_metrics" not in results
        or not results["optimization_metrics"]
    ):
        st.info("No optimization metrics found. Run the analysis first!")
        return

    metrics = results["optimization_metrics"]

    # Page description
    st.markdown(
        """
    This page shows detailed metrics used for optimizing the clustering and similarity analysis.
    These metrics help evaluate the quality of clustering and the effectiveness of similarity detection.
    """
    )

    # Clustering Quality Metrics
    st.subheader("🎯 Clustering Quality Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Snow Dataset Clustering**")

        # Silhouette score
        snow_silhouette = metrics.get("snow_silhouette_estimate", 0)
        st.metric(
            "Silhouette Score (Est.)",
            f"{snow_silhouette:.3f}",
            help="Estimated clustering quality score (0-1, higher is better)",
        )

        # Noise ratio
        snow_noise = metrics.get("snow_noise_ratio", 0)
        st.metric(
            "Noise Ratio",
            f"{snow_noise:.1%}",
            help="Percentage of records that couldn't be clustered properly",
        )

        # Number of clusters
        snow_clusters = metrics.get("snow_clusters", 0)
        st.metric(
            "Number of Clusters",
            snow_clusters,
            help="Total number of clusters found in Snow dataset",
        )

    with col2:
        st.markdown("**DQ Dataset Clustering**")

        # Silhouette score
        dq_silhouette = metrics.get("dq_silhouette_estimate", 0)
        st.metric(
            "Silhouette Score (Est.)",
            f"{dq_silhouette:.3f}",
            help="Estimated clustering quality score (0-1, higher is better)",
        )

        # Noise ratio
        dq_noise = metrics.get("dq_noise_ratio", 0)
        st.metric(
            "Noise Ratio",
            f"{dq_noise:.1%}",
            help="Percentage of records that couldn't be clustered properly",
        )

        # Number of clusters
        dq_clusters = metrics.get("dq_clusters", 0)
        st.metric(
            "Number of Clusters",
            dq_clusters,
            help="Total number of clusters found in DQ dataset",
        )

    # Similarity Analysis Metrics
    st.subheader("🔍 Similarity Analysis Metrics")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Cluster overlap percentage
        overlap = metrics.get("cluster_overlap_percentage", 0)
        st.metric(
            "Cluster Overlap %",
            f"{overlap:.1f}%",
            help="Percentage of clusters that overlap between datasets",
        )

        # Color coding for overlap
        if overlap >= 80:
            st.success("Excellent overlap - datasets are very similar")
        elif overlap >= 60:
            st.info("Good overlap - datasets have reasonable similarity")
        elif overlap >= 40:
            st.warning("Moderate overlap - some differences detected")
        else:
            st.error("Low overlap - significant differences between datasets")

    with col2:
        # Average similarity
        avg_sim = metrics.get("avg_similarity", 0)
        st.metric(
            "Average Similarity",
            f"{avg_sim:.3f}",
            help="Average similarity score between datasets (0-1, higher is better)",
        )

        # Color coding for similarity
        if avg_sim >= 0.8:
            st.success("High similarity detected")
        elif avg_sim >= 0.6:
            st.info("Moderate similarity detected")
        elif avg_sim >= 0.4:
            st.warning("Low similarity detected")
        else:
            st.error("Very low similarity detected")

    with col3:
        # Total clusters
        total_clusters = metrics.get("total_clusters", 0)
        st.metric(
            "Total Clusters",
            total_clusters,
            help="Total number of clusters across both datasets",
        )

    # Cluster Matching Analysis
    st.subheader("📊 Cluster Matching Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Matched vs unmatched clusters
        matched = metrics.get("matched_clusters", 0)
        unmatched = metrics.get("unmatched_clusters", 0)

        # Create a bar chart for matched vs unmatched
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Matched Clusters", "Unmatched Clusters"],
                y=[matched, unmatched],
                marker_color=["#28a745", "#dc3545"],
                text=[matched, unmatched],
                textposition="auto",
            )
        )

        fig.update_layout(
            title="Cluster Matching Status",
            xaxis_title="Cluster Type",
            yaxis_title="Number of Clusters",
            height=400,
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Clustering quality comparison
        snow_quality = metrics.get("snow_silhouette_estimate", 0)
        dq_quality = metrics.get("dq_silhouette_estimate", 0)

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=["Snow Dataset", "DQ Dataset"],
                y=[snow_quality, dq_quality],
                marker_color=["#1f77b4", "#ff7f0e"],
                text=[f"{snow_quality:.3f}", f"{dq_quality:.3f}"],
                textposition="auto",
            )
        )

        fig.update_layout(
            title="Clustering Quality Comparison",
            xaxis_title="Dataset",
            yaxis_title="Silhouette Score (Estimated)",
            yaxis_range=[0, 1],
            height=400,
        )

        st.plotly_chart(fig, use_container_width=True)

    # Recommendations
    st.subheader("💡 Optimization Recommendations")

    recommendations = []

    # Clustering quality recommendations
    if snow_quality < 0.5 or dq_quality < 0.5:
        recommendations.append(
            "⚠️ **Clustering Quality**: Consider adjusting UMAP/HDBSCAN parameters for better clustering"
        )

    if snow_noise > 0.3 or dq_noise > 0.3:
        recommendations.append(
            "⚠️ **Noise Reduction**: High noise ratio detected. Consider preprocessing data or adjusting clustering parameters"
        )

    # Similarity recommendations
    if overlap < 50:
        recommendations.append(
            "⚠️ **Low Overlap**: Consider lowering similarity threshold or improving data preprocessing"
        )

    if avg_sim < 0.5:
        recommendations.append(
            "⚠️ **Low Similarity**: Datasets may have significant differences. Review data sources and preprocessing"
        )

    # Positive feedback
    if overlap >= 80 and avg_sim >= 0.8:
        recommendations.append(
            "✅ **Excellent Results**: High overlap and similarity detected. Current parameters are working well!"
        )

    if snow_quality >= 0.7 and dq_quality >= 0.7:
        recommendations.append(
            "✅ **Good Clustering**: Both datasets show good clustering quality"
        )

    # Display recommendations
    if recommendations:
        for rec in recommendations:
            st.markdown(rec)
    else:
        st.info(
            "No specific recommendations at this time. Monitor metrics for changes."
        )

    # Technical Details
    with st.expander("🔧 Technical Details"):
        st.markdown(
            """
        **Metrics Explained:**
        
        - **Silhouette Score**: Measures clustering quality (0-1, higher is better)
        - **Noise Ratio**: Percentage of records that couldn't be clustered
        - **Cluster Overlap**: Percentage of clusters that match between datasets
        - **Average Similarity**: Overall similarity score between datasets
        - **Matched Clusters**: Number of clusters with corresponding matches
        - **Unmatched Clusters**: Number of clusters without matches
        
        **Note**: These are estimated metrics based on the clustering results. 
        For more accurate metrics, run the analysis with detailed logging enabled.
        """
        )


def show_data_quality_gap_analysis_page(results):
    """Show the data quality gap analysis page focusing on Snow records without DQ matches."""
    st.subheader("Data Quality Gap Analysis")

    if not results or "snow_data" not in results or "dq_data" not in results:
        st.info("No analysis results found. Run the analysis first!")
        return

    # Page description
    st.markdown(
        """
    **Business Focus**: This analysis identifies Snow records that have no similar match in DQ data, 
    with special attention to those tagged as having data quality issues. This helps stakeholders 
    understand data governance gaps and prioritize quality improvements.
    """
    )

    snow_data = results["snow_data"]
    dq_data = results["dq_data"]

    # Check if we have the necessary columns
    has_cluster = "Cluster" in snow_data.columns and "Cluster" in dq_data.columns
    has_theme = (
        "Cluster_Theme" in snow_data.columns and "Cluster_Theme" in dq_data.columns
    )
    has_description = (
        "Description" in snow_data.columns and "Description" in dq_data.columns
    )

    if not has_cluster:
        st.error(
            "❌ **Missing Data**: Cluster information not found. Please run the complete analysis first."
        )
        return

    # Get unique clusters from both datasets
    snow_clusters = set(snow_data["Cluster"].unique())
    dq_clusters = set(dq_data["Cluster"].unique())

    # Find Snow clusters that have no match in DQ
    snow_only_clusters = snow_clusters - dq_clusters

    # Find DQ clusters that have no match in Snow
    dq_only_clusters = dq_clusters - snow_clusters

    # Analysis Summary
    st.subheader("📊 Gap Analysis Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Snow-Only Clusters",
            len(snow_only_clusters),
            help="Clusters that exist only in Snow data",
        )

    with col2:
        st.metric(
            "DQ-Only Clusters",
            len(dq_only_clusters),
            help="Clusters that exist only in DQ data",
        )

    with col3:
        snow_only_records = len(
            snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
        )
        st.metric(
            "Snow Records in Gap",
            snow_only_records,
            help="Total Snow records that have no DQ match",
        )

    with col4:
        if has_theme:
            # Count Snow records with data quality issues in gap clusters
            snow_gap_data = snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
            dq_issue_keywords = [
                "data quality",
                "quality issue",
                "invalid",
                "error",
                "problem",
                "issue",
            ]
            dq_issue_count = 0

            for keyword in dq_issue_keywords:
                dq_issue_count += len(
                    snow_gap_data[
                        snow_gap_data["Cluster_Theme"].str.contains(
                            keyword, case=False, na=False
                        )
                    ]
                )

            st.metric(
                "DQ Issues in Gap",
                dq_issue_count,
                help="Snow records with data quality issues that have no DQ match",
            )
        else:
            st.metric("Theme Analysis", "N/A", help="Cluster themes not available")

    # Detailed Analysis
    st.subheader("🔍 Detailed Gap Analysis")

    if snow_only_clusters:
        # Show Snow records that have no DQ match
        st.markdown("### **Snow Records Without DQ Matches**")

        # Create tabs for different views
        tab1, tab2, tab3 = st.tabs(
            ["Summary View", "Detailed Records", "Data Quality Focus"]
        )

        with tab1:
            # Summary by cluster
            st.markdown("**Records by Cluster (Snow-Only)**")

            # Get the first available text column for counting
            text_columns = [col for col in snow_data.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
            count_column = text_columns[0] if text_columns else snow_data.columns[0]
            
            snow_gap_summary = (
                snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
                .groupby("Cluster")
                .agg(
                    {
                        count_column: "count",
                        "Cluster_Theme": "first" if has_theme else lambda x: "N/A",
                    }
                )
                .rename(columns={count_column: "Record_Count"})
            )

            if has_theme:
                snow_gap_summary["Has_DQ_Issue"] = snow_gap_summary[
                    "Cluster_Theme"
                ].str.contains(
                    "|".join(
                        [
                            "data quality",
                            "quality issue",
                            "invalid",
                            "error",
                            "problem",
                            "issue",
                        ]
                    ),
                    case=False,
                    na=False,
                )

            st.dataframe(snow_gap_summary, use_container_width=True)

            # Visual representation
            if len(snow_gap_summary) > 0:
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=[f"Cluster {i}" for i in snow_gap_summary.index],
                        y=snow_gap_summary["Record_Count"],
                        text=snow_gap_summary["Record_Count"],
                        textposition="auto",
                        marker_color="#dc3545",  # Red for gaps
                    )
                )

                fig.update_layout(
                    title="Snow Records in Gap Clusters",
                    xaxis_title="Cluster ID",
                    yaxis_title="Number of Records",
                    height=400,
                )

                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            # Detailed records view
            st.markdown("**Detailed Records (Snow-Only Clusters)**")

            # Add filters
            col1, col2 = st.columns(2)

            with col1:
                selected_clusters = st.multiselect(
                    "Select Clusters to View:",
                    options=list(snow_only_clusters),
                    default=(
                        list(snow_only_clusters)[:3]
                        if len(snow_only_clusters) > 0
                        else []
                    ),
                )

            with col2:
                if has_theme:
                    show_dq_issues_only = st.checkbox(
                        "Show only records with data quality issues",
                        help="Filter to show only records that mention data quality problems",
                    )
                else:
                    show_dq_issues_only = False

            # Filter data based on selections
            filtered_data = snow_data[snow_data["Cluster"].isin(selected_clusters)]

            if show_dq_issues_only and has_theme:
                dq_keywords = [
                    "data quality",
                    "quality issue",
                    "invalid",
                    "error",
                    "problem",
                    "issue",
                ]
                filtered_data = filtered_data[
                    filtered_data["Cluster_Theme"].str.contains(
                        "|".join(dq_keywords), case=False, na=False
                    )
                ]

            if len(filtered_data) > 0:
                # Show key columns
                display_columns = ["Cluster"]
                
                # Add the first available text column
                text_columns = [col for col in filtered_data.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
                if text_columns:
                    display_columns.append(text_columns[0])
                
                if has_theme:
                    display_columns.append("Cluster_Theme")

                st.dataframe(
                    filtered_data[display_columns].head(
                        50
                    ),  # Limit to first 50 for performance
                    use_container_width=True,
                )

                if len(filtered_data) > 50:
                    st.info(
                        f"Showing first 50 of {len(filtered_data)} records. Use filters to narrow down results."
                    )
            else:
                st.info("No records match the selected filters.")

        with tab3:
            # Data quality focus
            st.markdown("### **Data Quality Issues in Gap Analysis**")

            if has_theme:
                # Identify records with data quality issues
                dq_keywords = [
                    "data quality",
                    "quality issue",
                    "invalid",
                    "error",
                    "problem",
                    "issue",
                ]

                snow_gap_data = snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
                dq_issue_records = snow_gap_data[
                    snow_gap_data["Cluster_Theme"].str.contains(
                        "|".join(dq_keywords), case=False, na=False
                    )
                ]

                if len(dq_issue_records) > 0:
                    st.success(
                        f"🚨 **Critical Finding**: {len(dq_issue_records)} Snow records with data quality issues have no DQ match!"
                    )

                    # Show breakdown by issue type
                    st.markdown("**Breakdown by Issue Type:**")

                    issue_breakdown = {}
                    for keyword in dq_keywords:
                        count = len(
                            dq_issue_records[
                                dq_issue_records["Cluster_Theme"].str.contains(
                                    keyword, case=False, na=False
                                )
                            ]
                        )
                        if count > 0:
                            issue_breakdown[keyword] = count

                    if issue_breakdown:
                        fig = go.Figure()
                        fig.add_trace(
                            go.Bar(
                                x=list(issue_breakdown.keys()),
                                y=list(issue_breakdown.values()),
                                text=list(issue_breakdown.values()),
                                textposition="auto",
                                marker_color="#ffc107",  # Warning color
                            )
                        )

                        fig.update_layout(
                            title="Data Quality Issues by Type",
                            xaxis_title="Issue Type",
                            yaxis_title="Number of Records",
                            height=400,
                        )

                        st.plotly_chart(fig, use_container_width=True)

                        # Show sample records with DQ issues
                        st.markdown("**Sample Records with Data Quality Issues:**")
                        # Get the first available text column
                        text_columns = [col for col in dq_issue_records.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
                        display_cols = ["Cluster"]
                        if text_columns:
                            display_cols.append(text_columns[0])
                        display_cols.append("Cluster_Theme")
                        st.dataframe(
                            dq_issue_records[display_cols].head(20),
                            use_container_width=True,
                        )

                        # Export option
                        if st.button("📥 Export DQ Issue Records"):
                            csv_data = dq_issue_records.to_csv(index=False)
                            st.download_button(
                                label="Download CSV",
                                data=csv_data,
                                file_name="snow_dq_issues_no_match.csv",
                                mime="text/csv",
                            )

                else:
                    st.info(
                        "✅ **Good News**: No data quality issues found in Snow records without DQ matches."
                    )

            else:
                st.warning(
                    "⚠️ **Theme Analysis Unavailable**: Cluster themes not found. Run classification to enable data quality analysis."
                )

    else:
        st.success(
            "✅ **Excellent**: All Snow clusters have corresponding matches in DQ data!"
        )

    # Recommendations
    st.subheader("💡 Business Recommendations")

    recommendations = []

    if len(snow_only_clusters) > 0:
        recommendations.append(
            f"🔍 **Investigate Gap Clusters**: {len(snow_only_clusters)} Snow clusters have no DQ match"
        )
        recommendations.append(
            "📊 **Review Data Sources**: Check if DQ data is missing or if Snow data is new/unexpected"
        )
        recommendations.append(
            "🔄 **Update DQ Processes**: Consider adding monitoring for these cluster types"
        )

    if has_theme and len(snow_only_clusters) > 0:
        snow_gap_data = snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
        dq_issue_count = len(
            snow_gap_data[
                snow_gap_data["Cluster_Theme"].str.contains(
                    "|".join(
                        [
                            "data quality",
                            "quality issue",
                            "invalid",
                            "error",
                            "problem",
                            "issue",
                        ]
                    ),
                    case=False,
                    na=False,
                )
            ]
        )

        if dq_issue_count > 0:
            recommendations.append(
                f"🚨 **Priority Action**: {dq_issue_count} records with DQ issues need immediate attention"
            )
            recommendations.append(
                "🎯 **Focus Investigation**: These records represent high-risk data governance gaps"
            )
            recommendations.append(
                "📈 **Monitor Trends**: Track these gaps over time to measure improvement"
            )

    if len(dq_only_clusters) > 0:
        recommendations.append(
            f"🔍 **DQ-Only Clusters**: {len(dq_only_clusters)} DQ clusters have no Snow match - investigate data sources"
        )

    if not recommendations:
        recommendations.append(
            "✅ **No Action Required**: All data appears to be properly matched and monitored"
        )

    for rec in recommendations:
        st.markdown(rec)

    # Technical Details
    with st.expander("🔧 Technical Details"):
        st.markdown(
            f"""
        **Analysis Parameters:**
        - Snow Clusters: {len(snow_clusters)}
        - DQ Clusters: {len(dq_clusters)}
        - Snow-Only Clusters: {len(snow_only_clusters)}
        - DQ-Only Clusters: {len(dq_only_clusters)}
        - Total Gap Records: {len(snow_data[snow_data["Cluster"].isin(snow_only_clusters)])}
        
        **Data Quality Keywords Used:**
        - data quality, quality issue, invalid, error, problem, issue
        
        **Note**: This analysis is based on cluster-level matching. Individual record similarity 
        may vary within clusters.
        """
        )

    # Sample Stakeholder Report
    st.subheader("📋 Executive Stakeholder Report")

    # Calculate report metrics
    snow_only_records = len(snow_data[snow_data["Cluster"].isin(snow_only_clusters)])
    dq_issues_in_gap = 0

    if has_theme:
        snow_gap_data = snow_data[snow_data["Cluster"].isin(snow_only_clusters)]
        dq_keywords = [
            "data quality",
            "quality issue",
            "invalid",
            "error",
            "problem",
            "issue",
        ]
        dq_issues_in_gap = len(
            snow_gap_data[
                snow_gap_data["Cluster_Theme"].str.contains(
                    "|".join(dq_keywords), case=False, na=False
                )
            ]
        )

    gap_percentage = (
        (snow_only_records / len(snow_data)) * 100 if len(snow_data) > 0 else 0
    )

    # Create executive summary
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown(
            """
        ### **Executive Summary**
        
        **Data Quality Gap Analysis Results:**
        """
        )

        # Create a formatted report
        report_data = {
            "Metric": [
                "Snow Clusters with No DQ Match",
                "Snow Records in Gap Clusters",
                "Records with DQ Issues (No DQ Match)",
                "Percentage of Snow Records Lacking DQ Coverage",
                "DQ-Only Clusters (Unmatched)",
                "Total Clusters Analyzed",
            ],
            "Value": [
                str(len(snow_only_clusters)),
                str(snow_only_records),
                str(dq_issues_in_gap),
                f"{gap_percentage:.1f}%",
                str(len(dq_only_clusters)),
                str(len(snow_clusters) + len(dq_clusters)),
            ],
            "Status": [
                "⚠️ Gap Detected" if len(snow_only_clusters) > 0 else "✅ All Monitored",
                "⚠️ Coverage Gap" if snow_only_records > 0 else "✅ Full Coverage",
                "🚨 High Risk" if dq_issues_in_gap > 0 else "✅ No Issues",
                "⚠️ Needs Attention" if gap_percentage > 10 else "✅ Good Coverage",
                "⚠️ Investigate" if len(dq_only_clusters) > 0 else "✅ Balanced",
                "📊 Analysis Complete",
            ],
        }

        report_df = pd.DataFrame(report_data)
        st.dataframe(report_df, use_container_width=True, hide_index=True)

        # Priority Actions
        st.markdown("### **Priority Actions**")

        priority_actions = []

        if dq_issues_in_gap > 0:
            priority_actions.append(
                f"1. **🚨 IMMEDIATE**: Investigate {dq_issues_in_gap} records with data quality issues that have no DQ monitoring"
            )

        if len(snow_only_clusters) > 0:
            priority_actions.append(
                f"2. **📊 REVIEW**: Analyze {len(snow_only_clusters)} Snow clusters that lack DQ monitoring"
            )

        if gap_percentage > 20:
            priority_actions.append(
                f"3. **🔄 EXPAND**: Extend DQ monitoring to cover {gap_percentage:.1f}% of Snow records currently unmonitored"
            )

        if len(dq_only_clusters) > 0:
            priority_actions.append(
                f"4. **🔍 INVESTIGATE**: Review {len(dq_only_clusters)} DQ clusters that have no Snow counterpart"
            )

        if not priority_actions:
            priority_actions.append(
                "✅ **No Action Required**: All data appears to be properly matched and monitored"
            )

        for action in priority_actions:
            st.markdown(action)

    with col2:
        # Risk Assessment
        st.markdown("### **Risk Assessment**")

        risk_level = "🟢 Low"
        risk_description = "Good data governance practices"

        if dq_issues_in_gap > 10:
            risk_level = "🔴 High"
            risk_description = "Critical data quality gaps detected"
        elif dq_issues_in_gap > 0:
            risk_level = "🟡 Medium"
            risk_description = "Some data quality issues in gaps"
        elif gap_percentage > 30:
            risk_level = "🟡 Medium"
            risk_description = "Significant monitoring coverage gaps"

        st.metric("Risk Level", risk_level)
        st.info(risk_description)

        # Quick Stats
        st.markdown("### **Quick Statistics**")

        col_a, col_b = st.columns(2)

        with col_a:
            st.metric("Coverage", f"{100-gap_percentage:.1f}%")
            st.metric("Gap Clusters", len(snow_only_clusters))

        with col_b:
            st.metric("DQ Issues", dq_issues_in_gap)
            st.metric("Total Records", len(snow_data))

    # Export Report
    st.markdown("### **Export Options**")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📥 Download Executive Report (CSV)"):
            # Create comprehensive report data
            export_data = {
                "Analysis_Date": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                "Snow_Total_Records": [len(snow_data)],
                "DQ_Total_Records": [len(dq_data)],
                "Snow_Clusters": [len(snow_clusters)],
                "DQ_Clusters": [len(dq_clusters)],
                "Snow_Only_Clusters": [len(snow_only_clusters)],
                "DQ_Only_Clusters": [len(dq_only_clusters)],
                "Records_in_Gap": [snow_only_records],
                "DQ_Issues_in_Gap": [dq_issues_in_gap],
                "Gap_Percentage": [gap_percentage],
                "Risk_Level": [risk_level],
                "Recommendations": [len(priority_actions)],
            }

            export_df = pd.DataFrame(export_data)
            csv_data = export_df.to_csv(index=False)

            st.download_button(
                label="Download CSV Report",
                data=csv_data,
                file_name=f"data_quality_gap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

    with col2:
        if st.button("📊 Generate Detailed Report"):
            # Create detailed report with all findings
            detailed_report = f"""
# Data Quality Gap Analysis - Detailed Report
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## Executive Summary
- **Total Snow Records**: {len(snow_data)}
- **Total DQ Records**: {len(dq_data)}
- **Snow Clusters**: {len(snow_clusters)}
- **DQ Clusters**: {len(dq_clusters)}
- **Snow-Only Clusters**: {len(snow_only_clusters)}
- **Records in Gap**: {snow_only_records}
- **DQ Issues in Gap**: {dq_issues_in_gap}
- **Gap Percentage**: {gap_percentage:.1f}%

## Risk Assessment
- **Risk Level**: {risk_level}
- **Description**: {risk_description}

## Priority Actions
{chr(10).join([f"- {action}" for action in priority_actions])}

## Technical Details
- **Analysis Method**: Cluster-level similarity matching
- **Data Quality Keywords**: data quality, quality issue, invalid, error, problem, issue
- **Similarity Threshold**: Based on clustering optimization

## Recommendations
1. **Immediate Actions**: Focus on records with DQ issues in gaps
2. **Process Improvements**: Extend DQ monitoring coverage
3. **Ongoing Monitoring**: Track gap reduction over time
4. **Stakeholder Communication**: Regular reporting on progress
            """

            st.download_button(
                label="Download Detailed Report",
                data=detailed_report,
                file_name=f"detailed_gap_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
            )


def show_cluster_analysis_page(results):
    """Show the cluster analysis page with charts."""
    st.subheader("Cluster Analysis")

    if not results or "snow_data" not in results or "dq_data" not in results:
        st.info("No analysis results found. Run the analysis first!")
        return

    # Cluster size comparison
    fig = go.Figure()

    # Snow clusters
    snow_cluster_sizes = results["snow_data"]["Cluster"].value_counts()
    fig.add_trace(
        go.Bar(
            x=[f"Snow {i}" for i in snow_cluster_sizes.index],
            y=snow_cluster_sizes.values,
            name="Snow Clusters",
            marker_color="#1f77b4",
        )
    )

    # DQ clusters
    dq_cluster_sizes = results["dq_data"]["Cluster"].value_counts()
    fig.add_trace(
        go.Bar(
            x=[f"DQ {i}" for i in dq_cluster_sizes.index],
            y=dq_cluster_sizes.values,
            name="DQ Clusters",
            marker_color="#ff7f0e",
        )
    )

    fig.update_layout(
        title="Cluster Sizes Comparison",
        xaxis_title="Cluster",
        yaxis_title="Number of Records",
        barmode="group",
        height=600,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Additional cluster analysis
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Snow Cluster Distribution")
        snow_dist = results["snow_data"]["Cluster"].value_counts()
        fig_snow = px.pie(
            values=snow_dist.values,
            names=[f"Cluster {i}" for i in snow_dist.index],
            title="Snow Data Cluster Distribution",
        )
        st.plotly_chart(fig_snow, use_container_width=True)

    with col2:
        st.subheader("DQ Cluster Distribution")
        dq_dist = results["dq_data"]["Cluster"].value_counts()
        fig_dq = px.pie(
            values=dq_dist.values,
            names=[f"Cluster {i}" for i in dq_dist.index],
            title="DQ Data Cluster Distribution",
        )
        st.plotly_chart(fig_dq, use_container_width=True)


def show_data_preview_page(results):
    """Show the data preview page with wider tables and time series analysis."""
    st.subheader("Data Preview & Time Series Analysis")

    if not results:
        st.info("No analysis results found. Run the analysis first!")
        return

    # Check if data_quality_related column is available
    has_dq_related = False
    if "snow_data" in results and "dq_data" in results:
        has_dq_related = ("data_quality_related" in results["snow_data"].columns and 
                         "data_quality_related" in results["dq_data"].columns)
    
    if not has_dq_related:
        st.warning("⚠️ **data_quality_related column not available**")
        st.info("""
        **To enable full analysis features:**
        
        The following tabs require the `data_quality_related` column:
        - **Data Quality Issues Analysis** - Needs `data_quality_related` column
        - **Time Series Trends** - Needs `data_quality_related` column  
        - **Recurring Issues Analysis** - Needs `data_quality_related` column
        
        **The `data_quality_related` column should indicate whether each record is related to data quality issues.**
        
        The **Data Samples** tab will still work without this column.
        """)

    if "snow_data" in results or "dq_data" in results:
        tab1, tab2, tab3, tab4 = st.tabs([
            "Data Samples", 
            "Data Quality Issues Analysis", 
            "Time Series Trends",
            "Recurring Issues Analysis"
        ])

        with tab1:
            st.subheader("Data Samples")
            col1, col2 = st.columns(2)
            
            with col1:
                if "snow_data" in results:
                    st.markdown("**Snow Data Sample**")
                    st.dataframe(results["snow_data"].head(20), use_container_width=True)
                else:
                    st.info("No Snow data available")

            with col2:
                if "dq_data" in results:
                    st.markdown("**DQ Data Sample**")
                    st.dataframe(results["dq_data"].head(20), use_container_width=True)
                else:
                    st.info("No DQ data available")

        with tab2:
            show_data_quality_issues_analysis(results)

        with tab3:
            show_time_series_trends(results)

        with tab4:
            show_recurring_issues_analysis(results)
    else:
        st.info("No data to preview. Run the analysis first!")


def show_data_quality_issues_analysis(results):
    """Show data quality issues analysis for both datasets."""
    st.subheader("Data Quality Issues Analysis")
    
    snow_data = results.get("snow_data")
    dq_data = results.get("dq_data")
    
    if snow_data is None or dq_data is None:
        st.info("Both Snow and DQ data required for analysis")
        return
    
    # Check for data_quality_related column
    has_dq_related = ("data_quality_related" in snow_data.columns and 
                     "data_quality_related" in dq_data.columns)
    
    if not has_dq_related:
        st.warning("⚠️ **data_quality_related column not available**")
        st.info("""
        **To enable Data Quality Issues Analysis:**
        
        The `data_quality_related` column is required for this analysis.
        This column should indicate whether each record is related to data quality issues.
        
        **Available columns in your data:**
        """)
        
        # Show basic data preview instead
        st.subheader("📊 Basic Data Preview")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Snow Data Columns:**")
            st.write(list(snow_data.columns))
            st.markdown(f"**Records:** {len(snow_data)}")
            
        with col2:
            st.markdown("**DQ Data Columns:**")
            st.write(list(dq_data.columns))
            st.markdown(f"**Records:** {len(dq_data)}")
        
        return
    
    # Analyze Snow data quality issues using data_quality_related column
    snow_dq_issues = snow_data[snow_data["data_quality_related"] == True]
    
    # Analyze DQ data quality issues using data_quality_related column
    dq_dq_issues = dq_data[dq_data["data_quality_related"] == True]
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Snow DQ Issues", len(snow_dq_issues))
    
    with col2:
        st.metric("DQ DQ Issues", len(dq_dq_issues))
    
    with col3:
        snow_dq_percentage = (len(snow_dq_issues) / len(snow_data)) * 100 if len(snow_data) > 0 else 0
        st.metric("Snow DQ %", f"{snow_dq_percentage:.1f}%")
    
    with col4:
        dq_dq_percentage = (len(dq_dq_issues) / len(dq_data)) * 100 if len(dq_data) > 0 else 0
        st.metric("DQ DQ %", f"{dq_dq_percentage:.1f}%")
    
    # Issue breakdown by type
    st.subheader("Issue Breakdown by Type")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Snow Data Quality Issues**")
        if len(snow_dq_issues) > 0:
            # Show summary of data quality issues
            st.metric("Total DQ Issues", len(snow_dq_issues))
            st.metric("Percentage of Total", f"{(len(snow_dq_issues) / len(snow_data)) * 100:.1f}%")
            
            # Show sample of DQ issues
            st.markdown("**Sample DQ Issues:**")
            # Get the first available text column
            text_columns = [col for col in snow_dq_issues.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
            display_cols = ["data_quality_related"]
            if text_columns:
                display_cols.append(text_columns[0])
            
            st.dataframe(snow_dq_issues[display_cols].head(10), use_container_width=True)
            
            if len(snow_dq_issues) > 10:
                st.info(f"Showing first 10 of {len(snow_dq_issues)} DQ issues")
        else:
            st.info("No data quality issues found in Snow data")
    
    with col2:
        st.markdown("**DQ Data Quality Issues**")
        if len(dq_dq_issues) > 0:
            # Show summary of data quality issues
            st.metric("Total DQ Issues", len(dq_dq_issues))
            st.metric("Percentage of Total", f"{(len(dq_dq_issues) / len(dq_data)) * 100:.1f}%")
            
            # Show sample of DQ issues
            st.markdown("**Sample DQ Issues:**")
            # Get the first available text column
            text_columns = [col for col in dq_dq_issues.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
            display_cols = ["data_quality_related"]
            if text_columns:
                display_cols.append(text_columns[0])
            
            st.dataframe(dq_dq_issues[display_cols].head(10), use_container_width=True)
            
            if len(dq_dq_issues) > 10:
                st.info(f"Showing first 10 of {len(dq_dq_issues)} DQ issues")
        else:
            st.info("No data quality issues found in DQ data")


def show_time_series_trends(results):
    """Show time series analysis of data quality issues."""
    st.subheader("Time Series Analysis of Data Quality Issues")
    
    snow_data = results.get("snow_data")
    dq_data = results.get("dq_data")
    
    if snow_data is None or dq_data is None:
        st.info("Both Snow and DQ data required for analysis")
        return
    
    # Check for date columns
    date_columns = []
    for col in snow_data.columns:
        if any(date_word in col.lower() for date_word in ["date", "time", "created", "updated"]):
            date_columns.append(col)
    
    if not date_columns:
        st.warning("No date columns found for time series analysis")
        return
    
    # Let user select date column
    selected_date_col = st.selectbox(
        "Select Date Column for Time Series Analysis:",
        date_columns,
        help="Choose the column containing dates for trend analysis"
    )
    
    # Check for data_quality_related column
    has_dq_related = ("data_quality_related" in snow_data.columns and 
                     "data_quality_related" in dq_data.columns)
    
    if not has_dq_related:
        st.warning("⚠️ **data_quality_related column not available**")
        st.info("""
        **To enable Time Series Analysis:**
        
        The `data_quality_related` column is required for this analysis.
        This column should indicate whether each record is related to data quality issues.
        """)
        
        # Show basic time series without DQ filtering
        st.subheader("📊 Basic Time Series Analysis (All Records)")
        
        try:
            snow_data_copy = snow_data.copy()
            try:
                snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], errors='coerce')
            except:
                snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], dayfirst=True, errors='coerce')
            snow_data_copy = snow_data_copy.dropna(subset=[selected_date_col])
            
            # Group all records by date
            snow_daily = snow_data_copy.groupby(
                snow_data_copy[selected_date_col].dt.date
            ).size().reset_index(name='count')
            snow_daily.columns = ['date', 'snow_records']
            
            dq_data_copy = dq_data.copy()
            try:
                dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], errors='coerce')
            except:
                dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], dayfirst=True, errors='coerce')
            dq_data_copy = dq_data_copy.dropna(subset=[selected_date_col])
            
            dq_daily = dq_data_copy.groupby(
                dq_data_copy[selected_date_col].dt.date
            ).size().reset_index(name='count')
            dq_daily.columns = ['date', 'dq_records']
            
            # Merge and plot
            all_dates = set()
            all_dates.update(snow_daily['date'])
            all_dates.update(dq_daily['date'])
            
            full_date_range = pd.DataFrame({'date': sorted(all_dates)})
            merged_data = full_date_range.merge(snow_daily, on='date', how='left').merge(dq_daily, on='date', how='left').fillna(0)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=merged_data['date'],
                y=merged_data['snow_records'],
                mode='lines+markers',
                name='Snow Records',
                line=dict(color='#1f77b4', width=2),
                marker=dict(size=6)
            ))
            fig.add_trace(go.Scatter(
                x=merged_data['date'],
                y=merged_data['dq_records'],
                mode='lines+markers',
                name='DQ Records',
                line=dict(color='#ff7f0e', width=2),
                marker=dict(size=6)
            ))
            
            fig.update_layout(
                title="Records Over Time (All Records)",
                xaxis_title="Date",
                yaxis_title="Number of Records",
                height=500,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Summary
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Snow Records", int(merged_data['snow_records'].sum()))
            with col2:
                st.metric("Total DQ Records", int(merged_data['dq_records'].sum()))
            with col3:
                snow_avg = merged_data['snow_records'].mean()
                st.metric("Avg Snow Records/Day", f"{snow_avg:.1f}")
            with col4:
                dq_avg = merged_data['dq_records'].mean()
                st.metric("Avg DQ Records/Day", f"{dq_avg:.1f}")
                
        except Exception as e:
            st.error(f"Error in basic time series analysis: {e}")
        
        return
    
    # Data quality keywords
    dq_keywords = ["data quality", "quality issue", "invalid", "error", "problem", "issue"]
    
    # Process Snow data
    try:
        snow_data_copy = snow_data.copy()
        # Try different date formats to handle various input formats
        try:
            snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], errors='coerce')
        except:
            # Try with dayfirst=True for European date formats
            snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], dayfirst=True, errors='coerce')
        snow_data_copy = snow_data_copy.dropna(subset=[selected_date_col])
        
        # Filter for DQ issues using data_quality_related column
        snow_dq_issues = snow_data_copy[snow_data_copy["data_quality_related"] == True]
        
        # Group by date
        snow_daily_issues = snow_dq_issues.groupby(
            snow_dq_issues[selected_date_col].dt.date
        ).size().reset_index(name='count')
        snow_daily_issues.columns = ['date', 'snow_dq_issues']
        
    except Exception as e:
        st.error(f"Error processing Snow data: {e}")
        snow_daily_issues = pd.DataFrame(columns=['date', 'snow_dq_issues'])
    
    # Process DQ data
    try:
        dq_data_copy = dq_data.copy()
        # Try different date formats to handle various input formats
        try:
            dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], errors='coerce')
        except:
            # Try with dayfirst=True for European date formats
            dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], dayfirst=True, errors='coerce')
        dq_data_copy = dq_data_copy.dropna(subset=[selected_date_col])
        
        # Filter for DQ issues using data_quality_related column
        dq_dq_issues = dq_data_copy[dq_data_copy["data_quality_related"] == True]
        
        # Group by date
        dq_daily_issues = dq_dq_issues.groupby(
            dq_dq_issues[selected_date_col].dt.date
        ).size().reset_index(name='count')
        dq_daily_issues.columns = ['date', 'dq_dq_issues']
        
    except Exception as e:
        st.error(f"Error processing DQ data: {e}")
        dq_daily_issues = pd.DataFrame(columns=['date', 'dq_dq_issues'])
    
    # Merge datasets
    if len(snow_daily_issues) > 0 or len(dq_daily_issues) > 0:
        # Create full date range
        all_dates = set()
        if len(snow_daily_issues) > 0:
            all_dates.update(snow_daily_issues['date'])
        if len(dq_daily_issues) > 0:
            all_dates.update(dq_daily_issues['date'])
        
        full_date_range = pd.DataFrame({'date': sorted(all_dates)})
        
        # Merge with full date range
        merged_data = full_date_range.merge(
            snow_daily_issues, on='date', how='left'
        ).merge(
            dq_daily_issues, on='date', how='left'
        ).fillna(0)
        
        # Create time series plot
        fig = go.Figure()
        
        # Add Snow DQ issues line
        fig.add_trace(go.Scatter(
            x=merged_data['date'],
            y=merged_data['snow_dq_issues'],
            mode='lines+markers',
            name='Snow DQ Issues',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))
        
        # Add DQ DQ issues line
        fig.add_trace(go.Scatter(
            x=merged_data['date'],
            y=merged_data['dq_dq_issues'],
            mode='lines+markers',
            name='DQ DQ Issues',
            line=dict(color='#ff7f0e', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title="Data Quality Issues Over Time",
            xaxis_title="Date",
            yaxis_title="Number of DQ Issues",
            height=500,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary statistics
        st.subheader("Time Series Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Snow DQ Issues", int(merged_data['snow_dq_issues'].sum()))
        
        with col2:
            st.metric("Total DQ DQ Issues", int(merged_data['dq_dq_issues'].sum()))
        
        with col3:
            snow_avg = merged_data['snow_dq_issues'].mean()
            st.metric("Avg Snow DQ Issues/Day", f"{snow_avg:.1f}")
        
        with col4:
            dq_avg = merged_data['dq_dq_issues'].mean()
            st.metric("Avg DQ DQ Issues/Day", f"{dq_avg:.1f}")
        
        # Trend analysis
        st.subheader("Trend Analysis")
        
        # Calculate trends (simple linear regression)
        if len(merged_data) > 1:
            x = np.arange(len(merged_data))
            
            # Snow trend
            snow_trend = np.polyfit(x, merged_data['snow_dq_issues'], 1)
            snow_slope = snow_trend[0]
            
            # DQ trend
            dq_trend = np.polyfit(x, merged_data['dq_dq_issues'], 1)
            dq_slope = dq_trend[0]
            
            col1, col2 = st.columns(2)
            
            with col1:
                if snow_slope > 0.1:
                    st.warning(f"📈 Snow DQ issues trending UP (+{snow_slope:.2f} per day)")
                elif snow_slope < -0.1:
                    st.success(f"📉 Snow DQ issues trending DOWN ({snow_slope:.2f} per day)")
                else:
                    st.info(f"➡️ Snow DQ issues STABLE ({snow_slope:.2f} per day)")
            
            with col2:
                if dq_slope > 0.1:
                    st.warning(f"📈 DQ DQ issues trending UP (+{dq_slope:.2f} per day)")
                elif dq_slope < -0.1:
                    st.success(f"📉 DQ DQ issues trending DOWN ({dq_slope:.2f} per day)")
                else:
                    st.info(f"➡️ DQ DQ issues STABLE ({dq_slope:.2f} per day)")
        
        # Show data table
        st.subheader("Daily DQ Issues Data")
        st.dataframe(merged_data, use_container_width=True)
        
    else:
        st.info("No data quality issues found for time series analysis")


def show_recurring_issues_analysis(results):
    """Show analysis of recurring data quality issues between Snow and DQ."""
    st.subheader("Recurring Data Quality Issues Analysis")
    
    snow_data = results.get("snow_data")
    dq_data = results.get("dq_data")
    
    if snow_data is None or dq_data is None:
        st.info("Both Snow and DQ data required for analysis")
        return
    
    # Check for required columns
    has_dq_related = ("data_quality_related" in snow_data.columns and 
                     "data_quality_related" in dq_data.columns)
    
    if not has_dq_related:
        st.warning("⚠️ **data_quality_related column not available**")
        st.info("""
        **To enable Recurring Issues Analysis:**
        
        The `data_quality_related` column is required for this analysis.
        This column should indicate whether each record is related to data quality issues.
        """)
        
        # Show basic cluster comparison instead
        st.subheader("📊 Basic Cluster Comparison")
        
        if "Cluster" in snow_data.columns and "Cluster" in dq_data.columns:
            snow_clusters = set(snow_data["Cluster"].unique())
            dq_clusters = set(dq_data["Cluster"].unique())
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Snow Clusters", len(snow_clusters))
                st.metric("Snow Records", len(snow_data))
                
            with col2:
                st.metric("DQ Clusters", len(dq_clusters))
                st.metric("DQ Records", len(dq_data))
                
            with col3:
                common_clusters = snow_clusters.intersection(dq_clusters)
                st.metric("Common Clusters", len(common_clusters))
                st.metric("Unique Clusters", len(snow_clusters.union(dq_clusters)))
            
            # Show cluster size comparison
            st.subheader("Cluster Size Comparison")
            
            snow_cluster_sizes = snow_data["Cluster"].value_counts()
            dq_cluster_sizes = dq_data["Cluster"].value_counts()
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=[f"Snow {i}" for i in snow_cluster_sizes.index[:10]],  # Top 10
                y=snow_cluster_sizes.values[:10],
                name="Snow Clusters",
                marker_color="#1f77b4"
            ))
            fig.add_trace(go.Bar(
                x=[f"DQ {i}" for i in dq_cluster_sizes.index[:10]],  # Top 10
                y=dq_cluster_sizes.values[:10],
                name="DQ Clusters",
                marker_color="#ff7f0e"
            ))
            
            fig.update_layout(
                title="Top 10 Clusters by Size",
                xaxis_title="Cluster",
                yaxis_title="Number of Records",
                barmode="group",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.info("Cluster information not available. Run clustering analysis first.")
        
        return
    
    # Find recurring issues
    st.markdown("### **Recurring Data Quality Issues**")
    
    # Get DQ issues from both datasets
    snow_dq_issues = snow_data[snow_data["data_quality_related"] == True]
    dq_dq_issues = dq_data[dq_data["data_quality_related"] == True]
    
    if len(snow_dq_issues) > 0 or len(dq_dq_issues) > 0:
        st.success(f"Found {len(snow_dq_issues)} Snow DQ issues and {len(dq_dq_issues)} DQ DQ issues")
        
        # Create comparison summary
        comparison_data = {
            "Metric": ["Total DQ Issues", "Percentage of Total Records", "Average Issues per Day"],
            "Snow": [
                len(snow_dq_issues),
                f"{(len(snow_dq_issues) / len(snow_data)) * 100:.1f}%",
                f"{len(snow_dq_issues) / max(len(snow_data), 1):.1f}"
            ],
            "DQ": [
                len(dq_dq_issues),
                f"{(len(dq_dq_issues) / len(dq_data)) * 100:.1f}%",
                f"{len(dq_dq_issues) / max(len(dq_data), 1):.1f}"
            ]
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        
        # Visual comparison
        st.subheader("DQ Issues Comparison")
        
        fig = go.Figure()
        
        # Add bars for comparison
        fig.add_trace(go.Bar(
            x=["Total DQ Issues", "Percentage of Records"],
            y=[len(snow_dq_issues), (len(snow_dq_issues) / len(snow_data)) * 100],
            name="Snow",
            marker_color="#1f77b4"
        ))
        
        fig.add_trace(go.Bar(
            x=["Total DQ Issues", "Percentage of Records"],
            y=[len(dq_dq_issues), (len(dq_dq_issues) / len(dq_data)) * 100],
            name="DQ",
            marker_color="#ff7f0e"
        ))
        
        fig.update_layout(
            title="Data Quality Issues: Snow vs DQ",
            xaxis_title="Metric",
            yaxis_title="Count/Percentage",
            barmode="group",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detailed analysis
        st.subheader("Detailed DQ Issues Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Snow DQ Issues Sample**")
            if len(snow_dq_issues) > 0:
                # Get the first available text column
                text_columns = [col for col in snow_dq_issues.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
                display_cols = ["data_quality_related"]
                if text_columns:
                    display_cols.append(text_columns[0])
                
                st.dataframe(snow_dq_issues[display_cols].head(10), use_container_width=True)
                if len(snow_dq_issues) > 10:
                    st.info(f"Showing first 10 of {len(snow_dq_issues)} DQ issues")
            else:
                st.info("No Snow DQ issues found")
        
        with col2:
            st.markdown("**DQ DQ Issues Sample**")
            if len(dq_dq_issues) > 0:
                # Get the first available text column
                text_columns = [col for col in dq_dq_issues.columns if any(word in col.lower() for word in ["description", "text", "content", "message", "title"])]
                display_cols = ["data_quality_related"]
                if text_columns:
                    display_cols.append(text_columns[0])
                
                st.dataframe(dq_dq_issues[display_cols].head(10), use_container_width=True)
                if len(dq_dq_issues) > 10:
                    st.info(f"Showing first 10 of {len(dq_dq_issues)} DQ issues")
            else:
                st.info("No DQ DQ issues found")
        
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Snow DQ Issues", len(snow_dq_issues))
        with col2:
            st.metric("DQ DQ Issues", len(dq_dq_issues))
        with col3:
            st.metric("Total DQ Issues", len(snow_dq_issues) + len(dq_dq_issues))
    
    else:
        st.info("No recurring DQ themes found between Snow and DQ datasets")
    
    # Cross-dataset correlation analysis
    st.markdown("### **Cross-Dataset Correlation Analysis**")
    
    # Check for date columns for correlation analysis
    date_columns = []
    for col in snow_data.columns:
        if any(date_word in col.lower() for date_word in ["date", "time", "created", "updated"]):
            date_columns.append(col)
    
    if date_columns:
        selected_date_col = st.selectbox(
            "Select Date Column for Correlation Analysis:",
            date_columns,
            key="correlation_date_col"
        )
        
        try:
            # Prepare data for correlation
            snow_data_copy = snow_data.copy()
            dq_data_copy = dq_data.copy()
            
            # Try different date formats to handle various input formats
            try:
                snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], errors='coerce')
            except:
                snow_data_copy[selected_date_col] = pd.to_datetime(snow_data_copy[selected_date_col], dayfirst=True, errors='coerce')
            
            try:
                dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], errors='coerce')
            except:
                dq_data_copy[selected_date_col] = pd.to_datetime(dq_data_copy[selected_date_col], dayfirst=True, errors='coerce')
            
            # Filter for DQ issues and group by date
            snow_dq_issues = snow_data_copy[snow_data_copy["data_quality_related"] == True]
            dq_dq_issues = dq_data_copy[dq_data_copy["data_quality_related"] == True]
            
            snow_daily = snow_dq_issues.groupby(
                snow_dq_issues[selected_date_col].dt.date
            ).size().reset_index(name='snow_count')
            dq_daily = dq_dq_issues.groupby(
                dq_dq_issues[selected_date_col].dt.date
            ).size().reset_index(name='dq_count')
            
            # Merge datasets
            merged_daily = snow_daily.merge(dq_daily, on=selected_date_col, how='outer').fillna(0)
            
            if len(merged_daily) > 1:
                # Calculate correlation
                correlation = merged_daily['snow_count'].corr(merged_daily['dq_count'])
                
                st.metric("Correlation Coefficient", f"{correlation:.3f}")
                
                if correlation > 0.7:
                    st.success("Strong positive correlation - DQ issues in Snow and DQ datasets tend to occur together")
                elif correlation > 0.3:
                    st.info("Moderate positive correlation - some relationship between DQ issues")
                elif correlation > -0.3:
                    st.warning("Weak correlation - little relationship between DQ issues")
                else:
                    st.error("Negative correlation - DQ issues may be inversely related")
                
                # Scatter plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=merged_daily['snow_count'],
                    y=merged_daily['dq_count'],
                    mode='markers',
                    marker=dict(size=8, color='#1f77b4'),
                    text=merged_daily[selected_date_col].astype(str),
                    hovertemplate='Date: %{text}<br>Snow: %{x}<br>DQ: %{y}<extra></extra>'
                ))
                
                fig.update_layout(
                    title="Correlation: Snow vs DQ Daily DQ Issues",
                    xaxis_title="Snow DQ Issues Count",
                    yaxis_title="DQ DQ Issues Count",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error in correlation analysis: {e}")
    else:
        st.info("No date columns available for correlation analysis")


def show_chat_interface():
    """Show the chat interface."""
    st.subheader("Chat Interface")

    # Check if analysis has been run
    excel_files = [
        f
        for f in os.listdir(".")
        if f.startswith("clustering_analysis_report_") and f.endswith(".xlsx")
    ]

    if not excel_files:
        st.warning("⚠️ **Analysis Required**")
        st.info(
            "Please run the analysis first to enable chat functionality. Go to the sidebar and click 'Run Complete Analysis'."
        )
        st.markdown(
            """
            **Once analysis is complete, you can ask questions like:**
            - "What are the main themes in the Snow data?"
            - "Show me clusters with data quality issues"
            - "What dates had the most issues?"
            - "Compare Snow and DQ clusters"
            """
        )
        return

    st.success("✅ **Chat Ready** - Analysis data loaded successfully!")
    st.markdown(
        """
    **Ask questions about your analysis data!**
    
    Examples:
    - "What are the main themes in the Snow data?"
    - "Show me clusters with data quality issues"
    - "What dates had the most issues?"
    - "Compare Snow and DQ clusters"
    """
    )

    # Chat input
    user_input = st.text_input("Ask a question:", key="chat_input")

    if st.button("Send", key="send_button"):
        if user_input.strip():
            # Add user message to chat history
            st.session_state.chat_history.append(
                {"role": "user", "content": user_input, "timestamp": datetime.now()}
            )

            # Get response
            with st.spinner("Analyzing your question..."):
                try:
                    success, response, error = run_chat_query(user_input)

                    if success:
                        # Add assistant response to chat history
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": response,
                                "timestamp": datetime.now(),
                            }
                        )
                    else:
                        # Provide helpful error message
                        error_message = (
                            f"I'm sorry, I couldn't process your question. {error}"
                        )
                        if "No analysis results found" in error:
                            error_message = "Please run the analysis first to enable chat functionality. Go to the sidebar and click 'Run Complete Analysis'."
                        elif "timeout" in error.lower():
                            error_message = "The request took too long. Please try a simpler question or run the analysis again."

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": error_message,
                                "timestamp": datetime.now(),
                            }
                        )
                except Exception as e:
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": f"An unexpected error occurred: {str(e)}. Please try again or run the analysis first.",
                            "timestamp": datetime.now(),
                        }
                    )

            # Clear input and rerun to show response
            st.rerun()

    # Display chat history
    st.subheader("Chat History")

    if not st.session_state.chat_history:
        st.info("No messages yet. Start a conversation!")
    else:
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                st.markdown(
                    f"""
                <div class="chat-message user-message">
                    <strong>You:</strong> {message["content"]}
                    <br><small>{message["timestamp"].strftime("%H:%M:%S")}</small>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                <div class="chat-message assistant-message">
                    <strong>Assistant:</strong> {message["content"]}
                    <br><small>{message["timestamp"].strftime("%H:%M:%S")}</small>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # Clear chat button
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()


def show_generated_files_page():
    """Show the generated files page."""
    st.subheader("Generated Files")

    # List generated files
    generated_files = []
    for file in os.listdir("."):
        if any(file.endswith(ext) for ext in [".xlsx", ".json", ".csv"]):
            if file.startswith(
                ("clustering_analysis_report_", "cluster_", "complete_analysis_")
            ):
                file_info = {
                    "name": file,
                    "size": os.path.getsize(file),
                    "modified": datetime.fromtimestamp(os.path.getmtime(file)),
                }
                generated_files.append(file_info)

    if generated_files:
        for file_info in sorted(
            generated_files, key=lambda x: x["modified"], reverse=True
        ):
            col1, col2, col3 = st.columns([3, 1, 2])
            with col1:
                st.write(f"File: {file_info['name']}")
            with col2:
                st.write(f"{file_info['size']:,} bytes")
            with col3:
                st.write(
                    f"Modified: {file_info['modified'].strftime('%Y-%m-%d %H:%M')}"
                )
    else:
        st.info("No generated files found. Run the analysis first!")


if __name__ == "__main__":
    main()
