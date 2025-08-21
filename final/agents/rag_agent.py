"""
RAG Agent for ML Analysis System

This agent handles retrieval augmented generation for interactive queries,
providing dynamic schema analysis and complex analytical capabilities.
"""

import re
import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from .base_agent import BaseAgent


class IntelligentRAGAgent(BaseAgent):
    """
    Intelligent RAG Agent that dynamically analyzes column headings and answers complex analytical questions.

    This agent can:
    - Dynamically understand data schema from column names
    - Parse analytical questions without hardcoded patterns
    - Perform complex aggregations and correlations
    - Handle cross-dataset analysis
    - Provide robust and scalable responses
    """

    def __init__(
        self,
        bedrock_client,
        claude_model_id,
        chat_data,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the Intelligent RAG Agent."""
        super().__init__("IntelligentRAG", config)

        self.bedrock_client = bedrock_client
        self.claude_model_id = claude_model_id
        self.chat_data = chat_data
        self.schema_cache = {}

    def process(self, query: str) -> Dict[str, Any]:
        """
        Process a query and return a response.

        Args:
            query: The user's query

        Returns:
            Dictionary with response and metadata
        """
        start_time = pd.Timestamp.now()

        try:
            self.logger.info(f"Processing query: {query}")

            # Analyze schema if not already done
            if not self.schema_cache:
                self.analyze_schema()

            # Check if this is an analytical query
            if self.is_analytical_query(query):
                response = self.process_analytical_query(query)
            else:
                # For non-analytical queries, provide schema guidance
                response = self._create_analytical_prompt(query, self.schema_cache)

            duration = (pd.Timestamp.now() - start_time).total_seconds()
            self.log_operation("query_processing", True, duration)

            return {
                "status": "completed",
                "response": response,
                "query_type": (
                    "analytical" if self.is_analytical_query(query) else "general"
                ),
                "duration": duration,
            }

        except Exception as e:
            duration = (pd.Timestamp.now() - start_time).total_seconds()
            self.log_operation("query_processing", False, duration)
            self.logger.error(f"Query processing failed: {e}")

            return {"status": "failed", "error": str(e), "duration": duration}

    def analyze_schema(self):
        """Dynamically analyze the schema of available datasets."""
        try:
            schema_info = {
                "datasets": {},
                "column_mappings": {},
                "data_types": {},
                "relationships": {},
            }

            # Analyze Snow dataset
            if "snow_df" in self.chat_data and self.chat_data["snow_df"] is not None:
                snow_df = self.chat_data["snow_df"]
                schema_info["datasets"]["snow"] = {
                    "columns": list(snow_df.columns),
                    "shape": snow_df.shape,
                    "dtypes": snow_df.dtypes.to_dict(),
                    "sample_data": snow_df.head(3).to_dict("records"),
                }

                # Analyze data types
                for col in snow_df.columns:
                    schema_info["data_types"][f"snow.{col}"] = str(snow_df[col].dtype)

            # Analyze DQ dataset
            if "dq_df" in self.chat_data and self.chat_data["dq_df"] is not None:
                dq_df = self.chat_data["dq_df"]
                schema_info["datasets"]["dq"] = {
                    "columns": list(dq_df.columns),
                    "shape": dq_df.shape,
                    "dtypes": dq_df.dtypes.to_dict(),
                    "sample_data": dq_df.head(3).to_dict("records"),
                }

                # Analyze data types
                for col in dq_df.columns:
                    schema_info["data_types"][f"dq.{col}"] = str(dq_df[col].dtype)

            # Identify potential relationships
            schema_info["relationships"] = self._identify_relationships(schema_info)

            self.schema_cache = schema_info
            return schema_info

        except Exception as e:
            self.logger.error(f"Error analyzing schema: {e}")
            return {}

    def _identify_relationships(self, schema_info):
        """Identify potential relationships between datasets and columns."""
        relationships = {
            "common_columns": [],
            "similar_columns": [],
            "temporal_columns": [],
            "categorical_columns": [],
            "numerical_columns": [],
        }

        all_columns = {}
        for dataset_name, dataset_info in schema_info.get("datasets", {}).items():
            all_columns[dataset_name] = dataset_info.get("columns", [])

        # Find common columns
        if "snow" in all_columns and "dq" in all_columns:
            snow_cols = set(all_columns["snow"])
            dq_cols = set(all_columns["dq"])
            relationships["common_columns"] = list(snow_cols.intersection(dq_cols))

        # Identify column types
        for dataset_name, columns in all_columns.items():
            for col in columns:
                col_lower = col.lower()

                # Temporal columns
                if any(
                    time_word in col_lower
                    for time_word in ["date", "time", "created", "updated"]
                ):
                    relationships["temporal_columns"].append(f"{dataset_name}.{col}")

                # Categorical columns
                if any(
                    cat_word in col_lower
                    for cat_word in [
                        "category",
                        "type",
                        "status",
                        "priority",
                        "severity",
                        "location",
                        "user",
                        "opened_by",
                        "impacted_user",
                    ]
                ):
                    relationships["categorical_columns"].append(f"{dataset_name}.{col}")

                # Numerical columns
                if any(
                    num_word in col_lower
                    for num_word in ["id", "count", "number", "size", "amount"]
                ):
                    relationships["numerical_columns"].append(f"{dataset_name}.{col}")

        return relationships

    def is_analytical_query(self, query):
        """Detect if a query requires analytical processing."""
        analytical_keywords = [
            "most",
            "count",
            "how many",
            "what date",
            "by whom",
            "top",
            "highest",
            "lowest",
            "average",
            "sum",
            "total",
            "percentage",
            "ratio",
            "distribution",
            "trend",
            "pattern",
            "cluster",
            "themes",
            "list all",
            "show all",
        ]

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in analytical_keywords)

    def process_analytical_query(self, query, chat_history=None):
        """Process analytical queries with direct analysis capabilities."""
        try:
            # First attempt direct analysis
            direct_result = self._perform_analytical_analysis(query, self.schema_cache)
            if direct_result:
                # Convert raw analysis to conversational response
                conversational_response = self._convert_analysis_to_conversation(
                    query, direct_result, chat_history
                )
                return conversational_response

            # Fallback to LLM-based analysis
            prompt = self._create_analytical_prompt(
                query, self.schema_cache, chat_history
            )
            return self._generate_analytical_response(prompt)

        except Exception as e:
            self.logger.error(f"Error processing analytical query: {e}")
            return f" Error processing analytical query: {str(e)}"

    def _convert_analysis_to_conversation(
        self, query, analysis_result, chat_history=None
    ):
        """Convert raw analysis results into conversational responses."""
        try:
            # Create a prompt to convert the analysis into a conversational response
            prompt = f"""You are a helpful data analyst assistant. The user asked: "{query}"

Here is the raw analysis data:
{analysis_result}

Please provide a conversational response that directly answers the user's question. Be natural and helpful. Don't just repeat the raw data - interpret it and provide insights.

For example:
- If they ask "what dates did this occur?", tell them the specific dates
- If they ask "how many issues?", give them the count and context
- If they ask "where did this happen?", tell them the locations

Make your response conversational and helpful, not just a data dump."""

            # Use the LLM to generate a conversational response
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 500,
                "temperature": 0.3,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }

            import json

            request = json.dumps(messages_request)

            # Call Claude model
            response = self.bedrock_client.invoke_model(
                modelId=self.claude_model_id, body=request
            )

            response_body = json.loads(response.get("body").read())
            conversational_response = response_body["content"][0]["text"]

            return conversational_response

        except Exception as e:
            self.logger.error(f"Error converting analysis to conversation: {e}")
            # Fallback to a simple conversational wrapper
            return f"Based on the analysis, here's what I found:\n\n{analysis_result}"

    def _perform_analytical_analysis(self, query, schema_info):
        """Perform direct analytical analysis based on query patterns."""
        query_lower = query.lower()

        # Priority-based queries
        if "priority" in query_lower:
            return self._analyze_priority_based_queries(query)

        # Data quality issues analysis
        if any(
            phrase in query_lower
            for phrase in ["data quality issues", "dq issues", "quality issues"]
        ):
            if any(
                word in query_lower for word in ["date", "location", "user", "by whom"]
            ):
                return self._analyze_data_quality_issues_by_location_date_user()

        # Most issues by location/user
        if any(
            phrase in query_lower
            for phrase in ["most issues", "top issues", "highest issues"]
        ):
            if any(word in query_lower for word in ["location", "user", "opened_by"]):
                return self._analyze_most_issues_by_location_user()

        # Cluster themes analysis
        if any(
            phrase in query_lower for phrase in ["themes", "clusters", "cluster themes"]
        ):
            return self._analyze_cluster_themes()

        # Temporal analysis
        if any(word in query_lower for word in ["date", "time", "temporal", "when"]):
            return self._analyze_temporal_patterns()

        # Cluster-specific queries
        if "cluster" in query_lower and any(
            word in query_lower
            for word in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
        ):
            return self._analyze_cluster_details(query)

        # User location queries
        if any(
            word in query_lower for word in ["location", "based in", "where"]
        ) and any(word in query_lower for word in ["opened_by", "user", "who"]):
            return self._analyze_user_location(query)

        return None

    def _analyze_data_quality_issues_by_location_date_user(self):
        """Analyze data quality issues by date, location, and user."""
        try:
            snow_df = self.chat_data.get("snow_df")
            dq_df = self.chat_data.get("dq_df")

            if snow_df is None and dq_df is None:
                return " No data available for analysis."

            result = " **Data Quality Issues Analysis**\n\n"

            # Analyze Snow data
            if snow_df is not None and "data_quality_related" in snow_df.columns:
                snow_dq_issues = snow_df[snow_df["data_quality_related"] == "Yes"]

                if len(snow_dq_issues) > 0:
                    result += "**From ServiceNow Data:**\n"

                    # Date analysis
                    if "date" in snow_dq_issues.columns:
                        date_counts = snow_dq_issues["date"].value_counts()
                        if len(date_counts) > 0:
                            top_date = date_counts.index[0]
                            top_date_count = date_counts.iloc[0]
                            result += f" **Most issues by date**: {top_date} ({top_date_count} issues)\n"

                    # Location analysis
                    if "location" in snow_dq_issues.columns:
                        location_counts = snow_dq_issues["location"].value_counts()
                        if len(location_counts) > 0:
                            top_location = location_counts.index[0]
                            top_location_count = location_counts.iloc[0]
                            result += f" **Most issues by location**: {top_location} ({top_location_count} issues)\n"

                    # User analysis
                    if "opened_by" in snow_dq_issues.columns:
                        user_counts = snow_dq_issues["opened_by"].value_counts()
                        if len(user_counts) > 0:
                            top_user = user_counts.index[0]
                            top_user_count = user_counts.iloc[0]
                            result += f" **Most issues by user**: {top_user} ({top_user_count} issues)\n"

                    # Combined analysis (date + location + user)
                    if all(
                        col in snow_dq_issues.columns
                        for col in ["date", "location", "opened_by"]
                    ):
                        combined_counts = snow_dq_issues.groupby(
                            ["date", "location", "opened_by"]
                        ).size()
                        if len(combined_counts) > 0:
                            top_combination = combined_counts.idxmax()
                            top_combination_count = combined_counts.max()
                            result += f"\n **Top combination**: Date: {top_combination[0]}, Location: {top_combination[1]}, User: {top_combination[2]} ({top_combination_count} issues)\n"

            # Analyze DQ data (no location, but has date and Impacted User)
            if dq_df is not None and "data_quality_related" in dq_df.columns:
                dq_dq_issues = dq_df[dq_df["data_quality_related"] == "Yes"]

                if len(dq_dq_issues) > 0:
                    result += "\n**From Data Quality Data:**\n"

                    # Date analysis
                    if "date" in dq_dq_issues.columns:
                        date_counts = dq_dq_issues["date"].value_counts()
                        if len(date_counts) > 0:
                            top_date = date_counts.index[0]
                            top_date_count = date_counts.iloc[0]
                            result += f" **Most issues by date**: {top_date} ({top_date_count} issues)\n"

                    # Impacted User analysis
                    if "Impacted User" in dq_dq_issues.columns:
                        user_counts = dq_dq_issues["Impacted User"].value_counts()
                        if len(user_counts) > 0:
                            top_user = user_counts.index[0]
                            top_user_count = user_counts.iloc[0]
                            result += f" **Most issues by impacted user**: {top_user} ({top_user_count} issues)\n"

            # Summary
            total_snow_issues = (
                len(snow_dq_issues)
                if snow_df is not None and "data_quality_related" in snow_df.columns
                else 0
            )
            total_dq_issues = (
                len(dq_dq_issues)
                if dq_df is not None and "data_quality_related" in dq_df.columns
                else 0
            )
            result += f"\n **Summary**: Total data quality issues - ServiceNow: {total_snow_issues}, DQ: {total_dq_issues}"

            return result

        except Exception as e:
            self.logger.error(f"Error in data quality analysis: {e}")
            return f" Error performing analysis: {str(e)}"

    def _analyze_most_issues_by_location_user(self):
        """Analyze most issues by location and user."""
        try:
            snow_df = self.chat_data.get("snow_df")

            if snow_df is None:
                return " ServiceNow data not available for analysis."

            result = " **Most Issues Analysis**\n\n"

            # Location analysis
            if "location" in snow_df.columns:
                location_counts = snow_df["location"].value_counts()
                if len(location_counts) > 0:
                    result += " **Top 3 Locations by Issues:**\n"
                    for i, (location, count) in enumerate(
                        location_counts.head(3).items(), 1
                    ):
                        result += f"   {i}. {location}: {count} issues\n"

            # User analysis
            if "opened_by" in snow_df.columns:
                user_counts = snow_df["opened_by"].value_counts()
                if len(user_counts) > 0:
                    result += "\n **Top 3 Users by Issues:**\n"
                    for i, (user, count) in enumerate(user_counts.head(3).items(), 1):
                        result += f"   {i}. {user}: {count} issues\n"

            return result

        except Exception as e:
            self.logger.error(f"Error in location/user analysis: {e}")
            return f" Error performing analysis: {str(e)}"

    def _analyze_cluster_themes(self):
        """Analyze cluster themes."""
        try:
            snow_themes = self.chat_data.get("snow_themes", {})
            dq_themes = self.chat_data.get("dq_themes", {})

            result = " **Cluster Themes Analysis**\n\n"

            if snow_themes:
                result += "**ServiceNow Cluster Themes:**\n"
                for cluster_id, theme in snow_themes.items():
                    result += f"   • Cluster {cluster_id}: {theme}\n"

            if dq_themes:
                result += "\n**Data Quality Cluster Themes:**\n"
                for cluster_id, theme in dq_themes.items():
                    result += f"   • Cluster {cluster_id}: {theme}\n"

            return result

        except Exception as e:
            self.logger.error(f"Error in cluster themes analysis: {e}")
            return f" Error performing analysis: {str(e)}"

    def _analyze_temporal_patterns(self):
        """Analyze temporal patterns using both raw data and Excel report analysis."""
        try:
            snow_df = self.chat_data.get("snow_df")
            dq_df = self.chat_data.get("dq_df")

            result = " **Temporal Patterns Analysis**\n\n"

            # Try to load enriched temporal analysis from Excel report
            excel_temporal_data = self._load_excel_temporal_analysis()
            if excel_temporal_data:
                result += "**Enriched Temporal Analysis from Excel Report:**\n"
                result += excel_temporal_data
                result += "\n"

            # Analyze Snow data
            if snow_df is not None and "date" in snow_df.columns:
                # Convert to datetime if needed
                try:
                    snow_df["date"] = pd.to_datetime(snow_df["date"])
                except:
                    pass

                date_counts = snow_df["date"].value_counts()
                if len(date_counts) > 0:
                    result += "**ServiceNow Data - Top 5 Dates by Issues:**\n"
                    for i, (date, count) in enumerate(date_counts.head(5).items(), 1):
                        # Format date nicely
                        if hasattr(date, "strftime"):
                            formatted_date = date.strftime("%Y-%m-%d")
                        else:
                            formatted_date = str(date)
                        result += f"   {i}. {formatted_date}: {count} issues\n"

                    # Add date range information
                    min_date = snow_df["date"].min()
                    max_date = snow_df["date"].max()
                    if hasattr(min_date, "strftime"):
                        result += f"\n**Date Range**: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}\n"

            # Analyze DQ data
            if dq_df is not None and "date" in dq_df.columns:
                # Convert to datetime if needed
                try:
                    dq_df["date"] = pd.to_datetime(dq_df["date"])
                except:
                    pass

                date_counts = dq_df["date"].value_counts()
                if len(date_counts) > 0:
                    result += "\n**Data Quality Data - Top 5 Dates by Issues:**\n"
                    for i, (date, count) in enumerate(date_counts.head(5).items(), 1):
                        # Format date nicely
                        if hasattr(date, "strftime"):
                            formatted_date = date.strftime("%Y-%m-%d")
                        else:
                            formatted_date = str(date)
                        result += f"   {i}. {formatted_date}: {count} issues\n"

                    # Add date range information
                    min_date = dq_df["date"].min()
                    max_date = dq_df["date"].max()
                    if hasattr(min_date, "strftime"):
                        result += f"\n**Date Range**: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}\n"

            return result

        except Exception as e:
            self.logger.error(f"Error in temporal analysis: {e}")
            return f" Error performing analysis: {str(e)}"

    def _load_excel_temporal_analysis(self):
        """Load temporal analysis from the Excel report if available."""
        try:
            import os

            excel_files = [
                "clustering_analysis_report_latest.xlsx",
                "clustering_analysis_report.xlsx",
            ]

            for excel_file in excel_files:
                if os.path.exists(excel_file):
                    import pandas as pd

                    # Read the Summary_Statistics sheet
                    summary_df = pd.read_excel(
                        excel_file, sheet_name="Summary_Statistics"
                    )

                    # Filter for temporal analysis
                    temporal_data = summary_df[
                        summary_df["Category"] == "Temporal_Analysis"
                    ]

                    if len(temporal_data) > 0:
                        result = ""
                        for _, row in temporal_data.iterrows():
                            metric = row["Metric"]
                            value = row["Value"]

                            if "Date_Range" in metric:
                                result += f"   • {metric.replace('_', ' ')}: {value}\n"
                            elif "Records_" in metric:
                                # Format monthly records nicely
                                month = metric.replace("Records_", "")
                                result += f"   • {month}: {value} records\n"

                        return result

            return None

        except Exception as e:
            self.logger.error(f"Error loading Excel temporal analysis: {e}")
            return None

    def _analyze_cluster_details(self, query):
        """Analyze specific details for a cluster including users and locations."""
        try:
            query_lower = query.lower()

            # Extract cluster information from query
            cluster_id = None
            cluster_type = None

            # Look for cluster number
            cluster_match = re.search(r"cluster\s+(\d+)", query_lower)
            if cluster_match:
                cluster_id = int(cluster_match.group(1))

            # Determine cluster type (snow or dq)
            if "snow cluster" in query_lower or "snow" in query_lower:
                cluster_type = "snow"
            elif "dq cluster" in query_lower or "dq" in query_lower:
                cluster_type = "dq"
            else:
                # Default to snow if not specified
                cluster_type = "snow"

            if cluster_id is None:
                return " Please specify a cluster number (e.g., 'snow cluster 0' or 'cluster 5')"

            result = f" **Cluster {cluster_id} Details** ({cluster_type.upper()})\n\n"

            if cluster_type == "snow":
                return self._analyze_snow_cluster_details(cluster_id, query)
            else:
                return self._analyze_dq_cluster_details(cluster_id, query)

        except Exception as e:
            self.logger.error(f"Error in cluster details analysis: {e}")
            return f" Error analyzing cluster details: {str(e)}"

    def _analyze_snow_cluster_details(self, cluster_id, query):
        """Analyze Snow cluster details using LLM for intelligent response generation."""
        try:
            snow_df = self.chat_data.get("snow_df")
            snow_clusters = self.chat_data.get("snow_clusters")
            snow_themes = self.chat_data.get("snow_themes", {})

            if snow_df is None or snow_clusters is None:
                return " Snow data not available for analysis."

            # Filter data for the specific cluster
            cluster_mask = snow_clusters == cluster_id
            cluster_data = snow_df[cluster_mask]

            if len(cluster_data) == 0:
                return f" No data found for Snow Cluster {cluster_id}"

            theme = snow_themes.get(str(cluster_id), "Unknown Theme")

            # Prepare data for LLM analysis
            analysis_data = {
                "cluster_id": cluster_id,
                "cluster_type": "Snow",
                "theme": theme,
                "total_records": len(cluster_data),
                "users": {},
                "locations": {},
                "sample_descriptions": [],
                "data_quality_distribution": {},
                "priority_distribution": {},
            }

            # Analyze opened_by (names)
            if "opened_by" in cluster_data.columns:
                user_counts = cluster_data["opened_by"].value_counts()
                analysis_data["users"] = user_counts.to_dict()

            # Analyze location
            if "location" in cluster_data.columns:
                location_counts = cluster_data["location"].value_counts()
                analysis_data["locations"] = location_counts.to_dict()

            # Sample descriptions
            if "description" in cluster_data.columns:
                for desc in cluster_data["description"].head(3):
                    analysis_data["sample_descriptions"].append(desc)

            # Data quality classification
            if "data_quality_related" in cluster_data.columns:
                dq_counts = cluster_data["data_quality_related"].value_counts()
                analysis_data["data_quality_distribution"] = dq_counts.to_dict()

            # Priority distribution
            if "priority" in cluster_data.columns:
                priority_counts = cluster_data["priority"].value_counts()
                analysis_data["priority_distribution"] = priority_counts.to_dict()

            # Create LLM prompt for intelligent analysis
            prompt = self._create_cluster_analysis_prompt(query, analysis_data)

            # Generate LLM response
            return self._generate_analytical_response(prompt)

        except Exception as e:
            self.logger.error(f"Error in Snow cluster analysis: {e}")
            return f" Error analyzing Snow cluster: {str(e)}"

    def _analyze_dq_cluster_details(self, cluster_id, query):
        """Analyze DQ cluster details using LLM for intelligent response generation."""
        try:
            dq_df = self.chat_data.get("dq_df")
            dq_clusters = self.chat_data.get("dq_clusters")
            dq_themes = self.chat_data.get("dq_themes", {})

            if dq_df is None or dq_clusters is None:
                return " DQ data not available for analysis."

            # Filter data for the specific cluster
            cluster_mask = dq_clusters == cluster_id
            cluster_data = dq_df[cluster_mask]

            if len(cluster_data) == 0:
                return f" No data found for DQ Cluster {cluster_id}"

            theme = dq_themes.get(str(cluster_id), "Unknown Theme")

            # Prepare data for LLM analysis
            analysis_data = {
                "cluster_id": cluster_id,
                "cluster_type": "DQ",
                "theme": theme,
                "total_records": len(cluster_data),
                "impacted_users": {},
                "sample_descriptions": [],
                "data_quality_distribution": {},
                "er_severity_distribution": {},
            }

            # Analyze Impacted User
            if "Impacted User" in cluster_data.columns:
                user_counts = cluster_data["Impacted User"].value_counts()
                analysis_data["impacted_users"] = user_counts.to_dict()

            # Sample descriptions
            if "description" in cluster_data.columns:
                for desc in cluster_data["description"].head(3):
                    analysis_data["sample_descriptions"].append(desc)

            # Data quality classification
            if "data_quality_related" in cluster_data.columns:
                dq_counts = cluster_data["data_quality_related"].value_counts()
                analysis_data["data_quality_distribution"] = dq_counts.to_dict()

            # ER Severity distribution
            if "ER Severity" in cluster_data.columns:
                severity_counts = cluster_data["ER Severity"].value_counts()
                analysis_data["er_severity_distribution"] = severity_counts.to_dict()

            # Create LLM prompt for intelligent analysis
            prompt = self._create_cluster_analysis_prompt(query, analysis_data)

            # Generate LLM response
            return self._generate_analytical_response(prompt)

        except Exception as e:
            self.logger.error(f"Error in DQ cluster analysis: {e}")
            return f" Error analyzing DQ cluster: {str(e)}"

    def _analyze_priority_based_queries(self, query):
        """Analyze queries related to priority levels using LLM for intelligent response generation."""
        try:
            query_lower = query.lower()

            # Extract priority level from query
            import re

            priority_match = re.search(
                r"priority\s+([A-Z]\d+)", query_lower, re.IGNORECASE
            )
            if not priority_match:
                priority_match = re.search(r"([A-Z]\d+)", query_lower)

            if not priority_match:
                return "Please specify a priority level (e.g., A1, A5, A8)."

            priority_level = priority_match.group(1).upper()

            snow_df = self.chat_data.get("snow_df")
            dq_df = self.chat_data.get("dq_df")

            # Prepare data for LLM analysis
            analysis_data = {
                "priority_level": priority_level,
                "snow_data": None,
                "dq_data": None,
            }

            # Analyze Snow data
            if snow_df is not None and "priority" in snow_df.columns:
                snow_priority_data = snow_df[snow_df["priority"] == priority_level]
                if len(snow_priority_data) > 0:
                    analysis_data["snow_data"] = {
                        "total_records": len(snow_priority_data),
                        "descriptions": [],
                        "location_distribution": {},
                        "user_distribution": {},
                    }

                    # Extract descriptions with context
                    for idx, row in snow_priority_data.iterrows():
                        desc = row.get("description", "No description")
                        location = row.get("location", "Unknown")
                        opened_by = row.get("opened_by", "Unknown")
                        analysis_data["snow_data"]["descriptions"].append(
                            {
                                "description": desc,
                                "location": location,
                                "opened_by": opened_by,
                            }
                        )

                    # Location distribution
                    if "location" in snow_priority_data.columns:
                        location_counts = snow_priority_data["location"].value_counts()
                        analysis_data["snow_data"][
                            "location_distribution"
                        ] = location_counts.to_dict()

                    # User distribution
                    if "opened_by" in snow_priority_data.columns:
                        user_counts = snow_priority_data["opened_by"].value_counts()
                        analysis_data["snow_data"][
                            "user_distribution"
                        ] = user_counts.to_dict()

            # Analyze DQ data (no priority column, but we can show sample data)
            if dq_df is not None:
                analysis_data["dq_data"] = {
                    "total_records": len(dq_df),
                    "sample_descriptions": [],
                }

                # Extract sample descriptions
                for idx, row in dq_df.head(5).iterrows():
                    desc = row.get("description", "No description")
                    impacted_user = row.get("Impacted User", "Unknown")
                    analysis_data["dq_data"]["sample_descriptions"].append(
                        {"description": desc, "impacted_user": impacted_user}
                    )

            # Create LLM prompt for intelligent analysis
            prompt = self._create_priority_analysis_prompt(query, analysis_data)

            # Generate LLM response
            return self._generate_analytical_response(prompt)

        except Exception as e:
            self.logger.error(f"Error in priority analysis: {e}")
            return f" Error analyzing priority data: {str(e)}"

    def _create_priority_analysis_prompt(self, query, analysis_data):
        """Create a detailed prompt for priority-based analysis using LLM."""
        priority_level = analysis_data["priority_level"]

        prompt = f"""You are an expert data analyst. Analyze the following priority-based query and provide a comprehensive, human-like response.

**User Query:** {query}

**Priority Level:** {priority_level}

**Analysis Data:**

**ServiceNow Data (Priority {priority_level}):**
"""

        if analysis_data["snow_data"]:
            snow_data = analysis_data["snow_data"]
            prompt += f"- Total Records: {snow_data['total_records']}\n"

            if snow_data["descriptions"]:
                prompt += "- Descriptions:\n"
                for i, desc_info in enumerate(snow_data["descriptions"], 1):
                    prompt += f"  {i}. {desc_info['description']} (Location: {desc_info['location']}, Opened by: {desc_info['opened_by']})\n"

            if snow_data["location_distribution"]:
                prompt += (
                    f"- Location Distribution: {snow_data['location_distribution']}\n"
                )

            if snow_data["user_distribution"]:
                prompt += f"- User Distribution: {snow_data['user_distribution']}\n"
        else:
            prompt += "- No records found with this priority level\n"

        prompt += f"""
**Data Quality Data:**
"""

        if analysis_data["dq_data"]:
            dq_data = analysis_data["dq_data"]
            prompt += f"- Total Records: {dq_data['total_records']} (Note: DQ dataset doesn't have priority column)\n"

            if dq_data["sample_descriptions"]:
                prompt += "- Sample Descriptions:\n"
                for i, desc_info in enumerate(dq_data["sample_descriptions"], 1):
                    prompt += f"  {i}. {desc_info['description']} (Impacted User: {desc_info['impacted_user']})\n"
        else:
            prompt += "- No DQ data available\n"

        prompt += f"""
**Task:** Provide a comprehensive, human-like analysis of the priority {priority_level} data. Your response should:

1. Be conversational and natural-sounding
2. Highlight key insights about the priority {priority_level} issues
3. Provide context about the impact and distribution of these issues
4. Include relevant statistics and patterns
5. Explain what this data tells us about the organization's priority management
6. Use bullet points and formatting for clarity
7. Be informative but not overly technical

**Response:**"""

        return prompt

    def _create_cluster_analysis_prompt(self, query, analysis_data):
        """Create a detailed prompt for cluster-based analysis using LLM."""
        cluster_id = analysis_data["cluster_id"]
        cluster_type = analysis_data["cluster_type"]
        theme = analysis_data["theme"]

        prompt = f"""You are an expert data analyst. Analyze the following cluster-based query and provide a comprehensive, human-like response.

**User Query:** {query}

**Cluster Information:**
- Cluster ID: {cluster_id}
- Cluster Type: {cluster_type}
- Theme: {theme}
- Total Records: {analysis_data['total_records']}

**Analysis Data:**
"""

        if cluster_type == "Snow":
            # Snow cluster data
            if analysis_data["users"]:
                prompt += f"- Users (opened_by): {analysis_data['users']}\n"

            if analysis_data["locations"]:
                prompt += f"- Locations: {analysis_data['locations']}\n"

            if analysis_data["sample_descriptions"]:
                prompt += "- Sample Descriptions:\n"
                for i, desc in enumerate(analysis_data["sample_descriptions"], 1):
                    prompt += f"  {i}. {desc}\n"

            if analysis_data["data_quality_distribution"]:
                prompt += f"- Data Quality Distribution: {analysis_data['data_quality_distribution']}\n"

            if analysis_data["priority_distribution"]:
                prompt += f"- Priority Distribution: {analysis_data['priority_distribution']}\n"

        else:  # DQ cluster
            if analysis_data["impacted_users"]:
                prompt += f"- Impacted Users: {analysis_data['impacted_users']}\n"

            if analysis_data["sample_descriptions"]:
                prompt += "- Sample Descriptions:\n"
                for i, desc in enumerate(analysis_data["sample_descriptions"], 1):
                    prompt += f"  {i}. {desc}\n"

            if analysis_data["data_quality_distribution"]:
                prompt += f"- Data Quality Distribution: {analysis_data['data_quality_distribution']}\n"

            if analysis_data["er_severity_distribution"]:
                prompt += f"- ER Severity Distribution: {analysis_data['er_severity_distribution']}\n"

        prompt += f"""
**Task:** Provide a comprehensive, human-like analysis of the {cluster_type} Cluster {cluster_id} data. Your response should:

1. Be conversational and natural-sounding
2. Explain what this cluster represents based on its theme
3. Highlight key insights about the users, locations, and issues in this cluster
4. Provide context about the impact and distribution of these issues
5. Include relevant statistics and patterns
6. Explain what this data tells us about the organization's issue patterns
7. Use bullet points and formatting for clarity
8. Be informative but not overly technical
9. If applicable, mention any notable patterns in data quality classification or priority/severity distribution

**Response:**"""

        return prompt

    def _create_analytical_prompt(self, query, schema_info, chat_history=None):
        """Create a detailed prompt for analytical queries."""
        prompt = f"""You are an expert data analyst with access to the following datasets:

**Available Datasets:**
"""

        for dataset_name, dataset_info in schema_info.get("datasets", {}).items():
            prompt += f"""
**{dataset_name.upper()} Dataset:**
- Columns: {', '.join(dataset_info['columns'])}
- Shape: {dataset_info['shape']}
- Sample data: {dataset_info['sample_data'][:2] if dataset_info['sample_data'] else 'No sample data'}
"""

        prompt += f"""
**Column Relationships:**
- Common columns: {schema_info.get('relationships', {}).get('common_columns', [])}
- Temporal columns: {schema_info.get('relationships', {}).get('temporal_columns', [])}
- Categorical columns: {schema_info.get('relationships', {}).get('categorical_columns', [])}
- Numerical columns: {schema_info.get('relationships', {}).get('numerical_columns', [])}

**User Query:** {query}

**Task:** Provide a detailed analysis approach for answering this query. Include:
1. Which datasets and columns to use
2. What aggregations or calculations to perform
3. How to interpret the results
4. Any limitations or assumptions

**Response:**"""

        return prompt

    def _generate_analytical_response(self, prompt):
        """Generate response using the LLM."""
        try:
            # Prepare the request using Messages API format for Claude 3.7 Sonnet
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1024,
                "temperature": 0.3,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            # Call the Claude 3.7 Sonnet model via Bedrock
            response = self.bedrock_client.invoke_model(
                modelId=self.claude_model_id, body=request
            )

            # Parse the response for Messages API format
            response_body = json.loads(response["body"].read())

            # Handle Messages API response format
            if "content" in response_body and len(response_body["content"]) > 0:
                answer = response_body["content"][0]["text"]
            else:
                self.logger.error(
                    f"Unexpected Messages API response format: {response_body}"
                )
                return "Error: Could not generate response from LLM."

            return answer

        except Exception as e:
            self.logger.error(f"Error generating analytical response: {e}")
            return f" Error generating response: {str(e)}"

    def _analyze_user_location(self, query):
        """Analyze user location queries using LLM for intelligent response generation."""
        try:
            query_lower = query.lower()

            # Extract user name from query
            import re

            # Look for user names in the query
            snow_df = self.chat_data.get("snow_df")
            dq_df = self.chat_data.get("dq_df")

            if snow_df is None and dq_df is None:
                return " No data available for analysis."

            # Get all unique user names from both datasets
            snow_users = (
                set(snow_df["opened_by"].unique())
                if "opened_by" in snow_df.columns
                else set()
            )
            dq_users = (
                set(dq_df["Impacted User"].unique())
                if "Impacted User" in dq_df.columns
                else set()
            )
            all_users = snow_users.union(dq_users)

            # Find the user mentioned in the query
            mentioned_user = None
            for user in all_users:
                if user.lower() in query_lower:
                    mentioned_user = user
                    break

            if not mentioned_user:
                return " Please specify a user name to find their location."

            # Prepare data for LLM analysis
            analysis_data = {
                "user_name": mentioned_user,
                "snow_locations": [],
                "dq_locations": [],
                "total_snow_issues": 0,
                "total_dq_issues": 0,
            }

            # Analyze Snow data for the user
            if "opened_by" in snow_df.columns:
                user_snow_data = snow_df[snow_df["opened_by"] == mentioned_user]
                if len(user_snow_data) > 0:
                    analysis_data["total_snow_issues"] = len(user_snow_data)

                    # Get locations for this user
                    if "location" in user_snow_data.columns:
                        location_counts = user_snow_data["location"].value_counts()
                        for location, count in location_counts.items():
                            analysis_data["snow_locations"].append(
                                {"location": location, "count": count, "issues": []}
                            )

                        # Get sample issues for each location
                        for location_info in analysis_data["snow_locations"]:
                            location_data = user_snow_data[
                                user_snow_data["location"] == location_info["location"]
                            ]
                            for _, row in location_data.head(3).iterrows():
                                location_info["issues"].append(
                                    {
                                        "description": row.get(
                                            "description", "No description"
                                        ),
                                        "priority": row.get("priority", "Unknown"),
                                        "cluster_theme": row.get(
                                            "Cluster_Theme", "Unknown"
                                        ),
                                    }
                                )

            # Analyze DQ data for the user (if they appear as Impacted User)
            if "Impacted User" in dq_df.columns:
                user_dq_data = dq_df[dq_df["Impacted User"] == mentioned_user]
                if len(user_dq_data) > 0:
                    analysis_data["total_dq_issues"] = len(user_dq_data)

                    # DQ data doesn't have location, but we can show the issues
                    for _, row in user_dq_data.head(5).iterrows():
                        analysis_data["dq_locations"].append(
                            {
                                "description": row.get("description", "No description"),
                                "er_severity": row.get("ER Severity", "Unknown"),
                                "cluster_theme": row.get("Cluster_Theme", "Unknown"),
                            }
                        )

            # Create LLM prompt for intelligent analysis
            prompt = self._create_user_location_prompt(query, analysis_data)

            # Generate LLM response
            return self._generate_analytical_response(prompt)

        except Exception as e:
            self.logger.error(f"Error in user location analysis: {e}")
            return f" Error analyzing user location: {str(e)}"

    def _create_user_location_prompt(self, query, analysis_data):
        """Create a detailed prompt for user location analysis using LLM."""
        user_name = analysis_data["user_name"]

        prompt = f"""You are an expert data analyst. Analyze the following user location query and provide a comprehensive, human-like response.

**User Query:** {query}

**User Name:** {user_name}

**Analysis Data:**

**ServiceNow Data (User: {user_name}):**
- Total Issues: {analysis_data['total_snow_issues']}
"""

        if analysis_data["snow_locations"]:
            prompt += "- Locations and Issues:\n"
            for location_info in analysis_data["snow_locations"]:
                prompt += f"  • {location_info['location']}: {location_info['count']} issues\n"
                for issue in location_info["issues"]:
                    prompt += f"    - {issue['description']} (Priority: {issue['priority']}, Theme: {issue['cluster_theme']})\n"
        else:
            prompt += "- No ServiceNow issues found for this user\n"

        prompt += f"""
**Data Quality Data (User: {user_name}):**
- Total Issues: {analysis_data['total_dq_issues']}
"""

        if analysis_data["dq_locations"]:
            prompt += "- Issues:\n"
            for issue in analysis_data["dq_locations"]:
                prompt += f"  • {issue['description']} (Severity: {issue['er_severity']}, Theme: {issue['cluster_theme']})\n"
        else:
            prompt += "- No DQ issues found for this user\n"

        prompt += f"""
**Task:** Provide a comprehensive, human-like analysis of where {user_name} is based and their issue patterns. Your response should:

1. Be conversational and natural-sounding
2. Clearly state where {user_name} is based (from ServiceNow location data)
3. Provide context about their issue patterns and themes
4. Include relevant statistics about their issues
5. Explain what this data tells us about their role and impact
6. Use bullet points and formatting for clarity
7. Be informative but not overly technical
8. If the user appears in both datasets, explain the different contexts

**Response:**"""

        return prompt

    def get_schema_summary(self):
        """Get a formatted summary of the analyzed schema."""
        if not self.schema_cache:
            return " Schema not yet analyzed. Please run analyze_schema() first."

        summary = " **Schema Summary**\n\n"

        for dataset_name, dataset_info in self.schema_cache.get("datasets", {}).items():
            summary += f"**{dataset_name.upper()} Dataset:**\n"
            summary += f"- Columns: {', '.join(dataset_info['columns'])}\n"
            summary += f"- Shape: {dataset_info['shape']}\n"
            summary += f"- Data types: {len(dataset_info['dtypes'])} columns\n\n"

        relationships = self.schema_cache.get("relationships", {})
        if relationships:
            summary += "**Column Relationships:**\n"
            for rel_type, columns in relationships.items():
                if columns:
                    summary += f"- {rel_type.replace('_', ' ').title()}: {', '.join(columns)}\n"

        return summary
