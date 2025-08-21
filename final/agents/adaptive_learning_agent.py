"""
Adaptive Learning Agent for ML Analysis System

This agent learns from analysis patterns and optimizes parameters based on
historical performance, user feedback, and data characteristics.
"""

import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from .base_agent import BaseAgent


class AdaptiveLearningAgent(BaseAgent):
    """
    Adaptive Learning Agent that learns from analysis patterns and optimizes parameters.

    Responsibilities:
    - Learn from historical analysis performance
    - Optimize clustering and classification parameters
    - Adapt to different data characteristics
    - Provide parameter recommendations
    - Track and analyze performance patterns
    """

    def __init__(
        self,
        bedrock_client=None,
        claude_model_id=None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the Adaptive Learning Agent."""
        super().__init__("AdaptiveLearning", config)

        # LLM integration
        self.bedrock_client = bedrock_client
        self.claude_model_id = claude_model_id

        # Learning configuration
        self.learning_config = {
            "min_samples_for_learning": 10,
            "performance_threshold": 0.7,
            "parameter_optimization_enabled": True,
            "learning_rate": 0.1,
            "max_history_size": 1000,
        }

        # Performance history
        self.performance_history = []
        self.parameter_history = []
        self.data_characteristics_history = []

        # Learning models
        self.parameter_predictor = None
        self.performance_predictor = None
        self.scaler = StandardScaler()

        # Parameter optimization ranges
        self.parameter_ranges = {
            "umap_n_neighbors": (5, 50),
            "umap_min_dist": (0.0, 0.5),
            "hdbscan_min_cluster_size": (2, 20),
            "hdbscan_min_samples": (1, 10),
            "similarity_threshold": (0.1, 0.9),
            "classification_batch_size": (5, 20),
        }

        # Load existing models if available
        self.load_learning_models()

    def process(self, learning_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process learning data and update the agent's knowledge.

        Args:
            learning_data: Dictionary containing analysis results and metadata

        Returns:
            Dictionary with learning results and recommendations
        """
        start_time = datetime.now()

        try:
            self.logger.info("Starting adaptive learning process")

            # Validate input
            if not self.validate_learning_data(learning_data):
                raise ValueError("Invalid learning data provided")

            # Extract features from learning data
            features = self.extract_learning_features(learning_data)

            # Update performance history
            self.update_performance_history(learning_data, features)

            # Learn from the new data
            learning_results = self.learn_from_data(features, learning_data)

            # Generate parameter recommendations with LLM
            recommendations = self.generate_parameter_recommendations_with_llm(
                features, learning_data
            )

            # Update learning models
            self.update_learning_models()

            # Generate learning insights with LLM
            insights = self.generate_learning_insights_with_llm(
                learning_results, features
            )

            duration = (datetime.now() - start_time).total_seconds()
            self.log_operation("adaptive_learning", True, duration)

            return {
                "status": "completed",
                "learning_results": learning_results,
                "recommendations": recommendations,
                "insights": insights,
                "performance_metrics": self.calculate_performance_metrics(),
                "duration": duration,
            }

        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            self.log_operation("adaptive_learning", False, duration)
            self.logger.error(f"Adaptive learning failed: {e}")

            return {"status": "failed", "error": str(e), "duration": duration}

    def validate_learning_data(self, learning_data: Dict[str, Any]) -> bool:
        """Validate the learning data structure."""
        required_keys = ["analysis_results", "parameters_used", "performance_metrics"]

        for key in required_keys:
            if key not in learning_data:
                self.logger.error(f"Missing required key: {key}")
                return False

        return True

    def extract_learning_features(
        self, learning_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract features from learning data for model training."""
        features = {}

        # Data characteristics
        analysis_results = learning_data.get("analysis_results", {})
        datasets = analysis_results.get("datasets", {})

        for dataset_name, dataset in datasets.items():
            if isinstance(dataset, pd.DataFrame):
                features[f"{dataset_name}_size"] = len(dataset)
                features[f"{dataset_name}_columns"] = len(dataset.columns)
                features[f"{dataset_name}_missing_ratio"] = (
                    dataset.isnull().sum().sum() / (len(dataset) * len(dataset.columns))
                )

                # Text characteristics
                if "description" in dataset.columns:
                    text_lengths = dataset["description"].str.len()
                    features[f"{dataset_name}_avg_text_length"] = text_lengths.mean()
                    features[f"{dataset_name}_text_length_std"] = text_lengths.std()

        # Clustering characteristics
        clustering_results = analysis_results.get("clustering_results", {})
        for dataset_name, cluster_data in clustering_results.items():
            if "clusters" in cluster_data:
                clusters = cluster_data["clusters"]
                features[f"{dataset_name}_num_clusters"] = len(
                    np.unique(clusters[clusters != -1])
                )
                features[f"{dataset_name}_noise_ratio"] = (clusters == -1).sum() / len(
                    clusters
                )
                features[f"{dataset_name}_avg_cluster_size"] = len(clusters) / max(
                    1, len(np.unique(clusters[clusters != -1]))
                )

        # Performance metrics
        performance_metrics = learning_data.get("performance_metrics", {})
        features.update(
            {
                "silhouette_score": performance_metrics.get("silhouette_score", 0.0),
                "classification_accuracy": performance_metrics.get(
                    "classification_accuracy", 0.0
                ),
                "processing_time": performance_metrics.get("processing_time", 0.0),
                "memory_usage": performance_metrics.get("memory_usage", 0.0),
            }
        )

        return features

    def update_performance_history(
        self, learning_data: Dict[str, Any], features: Dict[str, Any]
    ):
        """Update performance history with new data."""
        # Add to performance history
        performance_record = {
            "timestamp": datetime.now().isoformat(),
            "features": features,
            "parameters": learning_data.get("parameters_used", {}),
            "performance": learning_data.get("performance_metrics", {}),
            "analysis_type": learning_data.get("analysis_type", "unknown"),
        }

        self.performance_history.append(performance_record)

        # Limit history size
        if len(self.performance_history) > self.learning_config["max_history_size"]:
            self.performance_history = self.performance_history[
                -self.learning_config["max_history_size"] :
            ]

        self.logger.info(
            f"Updated performance history. Total records: {len(self.performance_history)}"
        )

    def learn_from_data(
        self, features: Dict[str, Any], learning_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Learn from the new data and update models."""
        learning_results = {
            "models_updated": False,
            "performance_trends": {},
            "parameter_insights": {},
            "learning_progress": {},
        }

        # Check if we have enough data for learning
        if (
            len(self.performance_history)
            < self.learning_config["min_samples_for_learning"]
        ):
            learning_results["learning_progress"] = {
                "status": "insufficient_data",
                "required_samples": self.learning_config["min_samples_for_learning"],
                "current_samples": len(self.performance_history),
            }
            return learning_results

        # Analyze performance trends
        learning_results["performance_trends"] = self.analyze_performance_trends()

        # Extract parameter insights
        learning_results["parameter_insights"] = self.extract_parameter_insights()

        # Update learning models if performance is below threshold
        current_performance = learning_data.get("performance_metrics", {}).get(
            "overall_score", 0.0
        )
        if current_performance < self.learning_config["performance_threshold"]:
            self.update_learning_models()
            learning_results["models_updated"] = True

        return learning_results

    def analyze_performance_trends(self) -> Dict[str, Any]:
        """Analyze performance trends over time."""
        if len(self.performance_history) < 2:
            return {"status": "insufficient_data"}

        # Extract performance metrics over time
        timestamps = [
            pd.to_datetime(record["timestamp"]) for record in self.performance_history
        ]
        silhouette_scores = [
            record["performance"].get("silhouette_score", 0.0)
            for record in self.performance_history
        ]
        classification_accuracies = [
            record["performance"].get("classification_accuracy", 0.0)
            for record in self.performance_history
        ]
        processing_times = [
            record["performance"].get("processing_time", 0.0)
            for record in self.performance_history
        ]

        # Calculate trends
        trends = {
            "silhouette_score_trend": self.calculate_trend(silhouette_scores),
            "classification_accuracy_trend": self.calculate_trend(
                classification_accuracies
            ),
            "processing_time_trend": self.calculate_trend(processing_times),
            "overall_trend": (
                "improving"
                if np.mean(silhouette_scores[-5:]) > np.mean(silhouette_scores[:5])
                else "declining"
            ),
        }

        return trends

    def calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction for a list of values."""
        if len(values) < 2:
            return "insufficient_data"

        # Simple linear trend calculation
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0]

        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "declining"
        else:
            return "stable"

    def extract_parameter_insights(self) -> Dict[str, Any]:
        """Extract insights about parameter effectiveness."""
        insights = {}

        # Group by parameter values and analyze performance
        parameter_performance = {}

        for record in self.performance_history:
            params = record["parameters"]
            performance = record["performance"].get("silhouette_score", 0.0)

            for param_name, param_value in params.items():
                if param_name not in parameter_performance:
                    parameter_performance[param_name] = []
                parameter_performance[param_name].append((param_value, performance))

        # Analyze each parameter
        for param_name, param_data in parameter_performance.items():
            if len(param_data) < 3:
                continue

            # Find best performing parameter values
            sorted_data = sorted(param_data, key=lambda x: x[1], reverse=True)
            best_value = sorted_data[0][0]
            best_performance = sorted_data[0][1]

            # Calculate correlation
            values = [x[0] for x in param_data]
            performances = [x[1] for x in param_data]

            if len(set(values)) > 1:
                correlation = np.corrcoef(values, performances)[0, 1]
            else:
                correlation = 0.0

            insights[param_name] = {
                "best_value": best_value,
                "best_performance": best_performance,
                "correlation": correlation,
                "sample_count": len(param_data),
            }

        return insights

    def generate_parameter_recommendations(
        self, features: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate parameter recommendations based on learned patterns."""
        recommendations = {}

        if self.parameter_predictor is None:
            # Use default recommendations based on data characteristics
            recommendations = self.generate_default_recommendations(features)
        else:
            # Use learned model for recommendations
            recommendations = self.generate_learned_recommendations(features)

        return recommendations

    def generate_default_recommendations(
        self, features: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate default parameter recommendations based on data characteristics."""
        recommendations = {}

        # Base recommendations on data size
        total_size = sum([v for k, v in features.items() if k.endswith("_size")])

        if total_size < 100:
            # Small dataset
            recommendations["umap_n_neighbors"] = 5
            recommendations["umap_min_dist"] = 0.1
            recommendations["hdbscan_min_cluster_size"] = 2
            recommendations["hdbscan_min_samples"] = 1
            recommendations["similarity_threshold"] = 0.3
            recommendations["classification_batch_size"] = 5
        elif total_size < 1000:
            # Medium dataset
            recommendations["umap_n_neighbors"] = 15
            recommendations["umap_min_dist"] = 0.1
            recommendations["hdbscan_min_cluster_size"] = 5
            recommendations["hdbscan_min_samples"] = 3
            recommendations["similarity_threshold"] = 0.3
            recommendations["classification_batch_size"] = 10
        else:
            # Large dataset
            recommendations["umap_n_neighbors"] = 30
            recommendations["umap_min_dist"] = 0.1
            recommendations["hdbscan_min_cluster_size"] = 10
            recommendations["hdbscan_min_samples"] = 5
            recommendations["similarity_threshold"] = 0.3
            recommendations["classification_batch_size"] = 15

        # Adjust based on text characteristics
        avg_text_length = np.mean(
            [v for k, v in features.items() if k.endswith("_avg_text_length")]
        )
        if avg_text_length > 500:
            # Long texts - increase neighbors
            recommendations["umap_n_neighbors"] = min(
                50, recommendations["umap_n_neighbors"] + 10
            )

        return recommendations

    def generate_learned_recommendations(
        self, features: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate recommendations using learned models."""
        recommendations = {}

        # Prepare features for prediction
        feature_vector = self.prepare_feature_vector(features)

        # Predict optimal parameters
        for param_name in self.parameter_ranges.keys():
            if self.parameter_predictor is not None:
                # Use learned model to predict parameter value
                predicted_value = self.parameter_predictor.predict([feature_vector])[0]

                # Constrain to parameter range
                min_val, max_val = self.parameter_ranges[param_name]
                constrained_value = np.clip(predicted_value, min_val, max_val)

                recommendations[param_name] = constrained_value
            else:
                # Fallback to default recommendations
                recommendations.update(self.generate_default_recommendations(features))
                break

        return recommendations

    def prepare_feature_vector(self, features: Dict[str, Any]) -> List[float]:
        """Prepare feature vector for model prediction."""
        # Convert features to numerical vector
        feature_vector = []

        # Data size features
        feature_vector.extend(
            [
                features.get("snow_size", 0),
                features.get("dq_size", 0),
                features.get("snow_columns", 0),
                features.get("dq_columns", 0),
            ]
        )

        # Text characteristics
        feature_vector.extend(
            [
                features.get("snow_avg_text_length", 0),
                features.get("dq_avg_text_length", 0),
                features.get("snow_text_length_std", 0),
                features.get("dq_text_length_std", 0),
            ]
        )

        # Clustering characteristics
        feature_vector.extend(
            [
                features.get("snow_num_clusters", 0),
                features.get("dq_num_clusters", 0),
                features.get("snow_noise_ratio", 0),
                features.get("dq_noise_ratio", 0),
            ]
        )

        # Performance metrics
        feature_vector.extend(
            [
                features.get("silhouette_score", 0),
                features.get("classification_accuracy", 0),
                features.get("processing_time", 0),
            ]
        )

        return feature_vector

    def update_learning_models(self):
        """Update learning models with current performance history."""
        if (
            len(self.performance_history)
            < self.learning_config["min_samples_for_learning"]
        ):
            return

        # Prepare training data
        X = []  # Features
        y_params = {}  # Parameter targets
        y_performance = []  # Performance targets

        for record in self.performance_history:
            features = record["features"]
            parameters = record["parameters"]
            performance = record["performance"].get("silhouette_score", 0.0)

            # Prepare feature vector
            feature_vector = self.prepare_feature_vector(features)
            X.append(feature_vector)
            y_performance.append(performance)

            # Prepare parameter targets
            for param_name in self.parameter_ranges.keys():
                if param_name not in y_params:
                    y_params[param_name] = []
                y_params[param_name].append(parameters.get(param_name, 0.0))

        if len(X) < 5:
            return

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train parameter prediction model
        if len(y_params) > 0:
            self.parameter_predictor = RandomForestRegressor(
                n_estimators=50, random_state=42
            )
            # Use the most common parameter as target for now
            most_common_param = max(y_params.keys(), key=lambda k: len(y_params[k]))
            self.parameter_predictor.fit(X_scaled, y_params[most_common_param])

        # Train performance prediction model
        self.performance_predictor = RandomForestRegressor(
            n_estimators=50, random_state=42
        )
        self.performance_predictor.fit(X_scaled, y_performance)

        self.logger.info("Updated learning models with new data")

    def calculate_performance_improvement(self) -> Dict[str, Any]:
        """Calculate performance improvement over time."""
        if len(self.performance_history) < 10:
            return {"status": "insufficient_data"}

        # Compare recent performance vs historical performance
        recent_performance = [
            record["performance"].get("silhouette_score", 0.0)
            for record in self.performance_history[-5:]
        ]
        historical_performance = [
            record["performance"].get("silhouette_score", 0.0)
            for record in self.performance_history[:-5]
        ]

        if len(historical_performance) == 0:
            return {"status": "insufficient_historical_data"}

        recent_avg = np.mean(recent_performance)
        historical_avg = np.mean(historical_performance)

        improvement = (
            (recent_avg - historical_avg) / historical_avg if historical_avg > 0 else 0
        )

        return {
            "recent_average": recent_avg,
            "historical_average": historical_avg,
            "improvement_percentage": improvement * 100,
            "trend": "improving" if improvement > 0 else "declining",
        }

    def save_learning_models(self):
        """Save learning models to disk."""
        try:
            models_data = {
                "parameter_predictor": self.parameter_predictor,
                "performance_predictor": self.performance_predictor,
                "scaler": self.scaler,
                "performance_history": self.performance_history,
                "timestamp": datetime.now().isoformat(),
            }

            with open("adaptive_learning_models.pkl", "wb") as f:
                pickle.dump(models_data, f)

            self.logger.info("Saved learning models to disk")

        except Exception as e:
            self.logger.error(f"Failed to save learning models: {e}")

    def load_learning_models(self):
        """Load learning models from disk."""
        try:
            with open("adaptive_learning_models.pkl", "rb") as f:
                models_data = pickle.load(f)

            self.parameter_predictor = models_data.get("parameter_predictor")
            self.performance_predictor = models_data.get("performance_predictor")
            self.scaler = models_data.get("scaler", StandardScaler())
            self.performance_history = models_data.get("performance_history", [])

            self.logger.info("Loaded learning models from disk")

        except FileNotFoundError:
            self.logger.info("No existing learning models found. Starting fresh.")
        except Exception as e:
            self.logger.error(f"Failed to load learning models: {e}")

    def get_learning_summary(self) -> Dict[str, Any]:
        """Get a summary of the learning progress."""
        return {
            "total_learning_samples": len(self.performance_history),
            "models_trained": self.parameter_predictor is not None,
            "performance_trends": self.analyze_performance_trends(),
            "parameter_insights": self.extract_parameter_insights(),
            "learning_config": self.learning_config,
        }

    def generate_parameter_recommendations_with_llm(
        self, features: Dict[str, Any], learning_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate human-like parameter recommendations using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_parameter_recommendations(features)

        try:
            # Prepare context for LLM
            context = {
                "data_characteristics": self.extract_data_characteristics_for_llm(
                    learning_data
                ),
                "performance_history": self.extract_performance_history_for_llm(),
                "current_performance": self.extract_current_performance(learning_data),
                "parameter_insights": self.extract_parameter_insights(features),
            }

            prompt = f"""You are an expert ML optimization specialist. Generate intelligent, human-like parameter recommendations for an ML analysis pipeline based on historical performance and data characteristics.

**Data Characteristics:**
{context['data_characteristics']}

**Performance History:**
{context['performance_history']}

**Current Performance:**
{context['current_performance']}

**Parameter Insights:**
{context['parameter_insights']}

**Task:** Generate specific, actionable parameter recommendations that:
1. Explain why each recommendation is made based on the data
2. Provide context about expected performance improvements
3. Consider the trade-offs between different parameter choices
4. Sound like advice from an experienced ML engineer
5. Are practical and implementable

Format your response as a JSON object with the following structure:
{{
    "recommendations": [
        {{
            "parameter": "parameter_name",
            "recommended_value": "value",
            "reasoning": "explanation of why this value is recommended",
            "expected_impact": "high/medium/low",
            "confidence": "high/medium/low"
        }}
    ],
    "overall_strategy": "brief explanation of the overall optimization strategy",
    "implementation_priority": ["param1", "param2", ...]
}}"""

            # Generate LLM response
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 800,
                "temperature": 0.3,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            response = self.bedrock_client.invoke_model(
                modelId=self.claude_model_id, body=request
            )

            response_body = json.loads(response["body"].read())

            if "content" in response_body and len(response_body["content"]) > 0:
                try:
                    return json.loads(response_body["content"][0]["text"])
                except json.JSONDecodeError:
                    return self.generate_parameter_recommendations(features)
            else:
                return self.generate_parameter_recommendations(features)

        except Exception as e:
            self.logger.error(f"LLM parameter recommendations failed: {e}")
            return self.generate_parameter_recommendations(features)

    def generate_learning_insights_with_llm(
        self, learning_results: Dict[str, Any], features: Dict[str, Any]
    ) -> str:
        """Generate human-like learning insights using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_learning_insights(learning_results)

        try:
            # Prepare context for LLM
            context = {
                "learning_progress": self.extract_learning_progress(learning_results),
                "performance_trends": self.extract_performance_trends(),
                "data_patterns": self.extract_data_patterns(features),
                "optimization_opportunities": self.extract_optimization_opportunities(
                    learning_results
                ),
            }

            prompt = f"""You are an expert ML optimization analyst. Generate insightful, human-like observations about the learning progress and optimization opportunities for an ML analysis pipeline.

**Learning Progress:**
{context['learning_progress']}

**Performance Trends:**
{context['performance_trends']}

**Data Patterns:**
{context['data_patterns']}

**Optimization Opportunities:**
{context['optimization_opportunities']}

**Task:** Write a comprehensive, conversational analysis that:
1. Explains what the system has learned about the data and parameters
2. Identifies key patterns and trends in performance
3. Highlights optimization opportunities and their potential impact
4. Provides context about the learning journey and progress
5. Sounds like it was written by an experienced ML analyst

Write in a professional but conversational tone, as if explaining insights to a technical stakeholder."""

            # Generate LLM response
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 600,
                "temperature": 0.7,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            response = self.bedrock_client.invoke_model(
                modelId=self.claude_model_id, body=request
            )

            response_body = json.loads(response["body"].read())

            if "content" in response_body and len(response_body["content"]) > 0:
                return response_body["content"][0]["text"]
            else:
                return self.generate_learning_insights(learning_results)

        except Exception as e:
            self.logger.error(f"LLM learning insights failed: {e}")
            return self.generate_learning_insights(learning_results)

    def explain_parameter_choice_with_llm(
        self, parameter: str, value: Any, reasoning: str, context: Dict[str, Any]
    ) -> str:
        """Use LLM to explain parameter choices in human terms."""
        if not self.bedrock_client or not self.claude_model_id:
            return f"Parameter {parameter}: {value} - {reasoning}"

        try:
            prompt = f"""You are an expert ML engineer. Explain a parameter optimization choice in clear, human terms that a technical stakeholder can understand.

**Parameter:** {parameter}
**Recommended Value:** {value}
**Technical Reasoning:** {reasoning}
**Context:** {json.dumps(context, indent=2)}

**Task:** Write a brief, conversational explanation that:
1. Explains why this parameter value is optimal for this data
2. Describes the expected performance impact
3. Provides context about the trade-offs involved
4. Sounds like it was written by an experienced engineer
5. Is technical but accessible

Keep it concise (2-3 sentences) and focus on practical implications."""

            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 200,
                "temperature": 0.7,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            response = self.bedrock_client.invoke_model(
                modelId=self.claude_model_id, body=request
            )

            response_body = json.loads(response["body"].read())

            if "content" in response_body and len(response_body["content"]) > 0:
                return response_body["content"][0]["text"]
            else:
                return f"Parameter {parameter}: {value} - {reasoning}"

        except Exception as e:
            self.logger.error(f"LLM parameter explanation failed: {e}")
            return f"Parameter {parameter}: {value} - {reasoning}"

    def extract_data_characteristics_for_llm(
        self, learning_data: Dict[str, Any]
    ) -> str:
        """Extract data characteristics for LLM context."""
        characteristics = []
        if "snow_df" in learning_data and learning_data["snow_df"] is not None:
            snow_df = learning_data["snow_df"]
            characteristics.append(
                f"ServiceNow data: {snow_df.shape[0]} records, {snow_df.shape[1]} columns"
            )
            if "description" in snow_df.columns:
                avg_desc_length = snow_df["description"].str.len().mean()
                characteristics.append(
                    f"Average description length: {avg_desc_length:.1f} characters"
                )

        if "dq_df" in learning_data and learning_data["dq_df"] is not None:
            dq_df = learning_data["dq_df"]
            characteristics.append(
                f"Data Quality data: {dq_df.shape[0]} records, {dq_df.shape[1]} columns"
            )

        return (
            "; ".join(characteristics)
            if characteristics
            else "Data characteristics not available"
        )

    def extract_performance_history_for_llm(self) -> str:
        """Extract performance history for LLM context."""
        if len(self.performance_history) < 2:
            return "Insufficient performance history for analysis"

        recent_performance = self.performance_history[-5:]  # Last 5 entries
        avg_performance = np.mean(
            [p.get("overall_score", 0) for p in recent_performance]
        )
        trend = (
            "improving"
            if len(recent_performance) >= 2
            and recent_performance[-1].get("overall_score", 0)
            > recent_performance[0].get("overall_score", 0)
            else "stable"
        )

        return f"Recent performance: {avg_performance:.2f} average, trend: {trend}"

    def extract_current_performance(self, learning_data: Dict[str, Any]) -> str:
        """Extract current performance for LLM context."""
        if "performance_metrics" in learning_data:
            metrics = learning_data["performance_metrics"]
            return f"Current performance: {metrics.get('overall_score', 0):.2f}"
        return "Current performance metrics not available"

    def extract_parameter_insights(self, features: Dict[str, Any]) -> str:
        """Extract parameter insights for LLM context."""
        insights = []
        for param, value in features.items():
            if param in self.parameter_ranges:
                min_val, max_val = self.parameter_ranges[param]
                if value < (min_val + max_val) / 2:
                    insights.append(f"{param}: Using conservative value ({value})")
                else:
                    insights.append(f"{param}: Using aggressive value ({value})")
        return "; ".join(insights) if insights else "No parameter insights available"

    def extract_learning_progress(self, learning_results: Dict[str, Any]) -> str:
        """Extract learning progress for LLM context."""
        progress = []
        if "models_updated" in learning_results:
            progress.append(f"Models updated: {learning_results['models_updated']}")
        if "new_patterns_learned" in learning_results:
            progress.append(f"New patterns: {learning_results['new_patterns_learned']}")
        return "; ".join(progress) if progress else "Learning progress not available"

    def extract_performance_trends(self) -> str:
        """Extract performance trends for LLM context."""
        if len(self.performance_history) < 3:
            return "Insufficient data for trend analysis"

        scores = [p.get("overall_score", 0) for p in self.performance_history[-10:]]
        if len(scores) >= 3:
            trend = (
                "improving"
                if scores[-1] > scores[0]
                else "declining" if scores[-1] < scores[0] else "stable"
            )
            return f"Performance trend: {trend} over last {len(scores)} runs"
        return "Trend analysis not available"

    def extract_data_patterns(self, features: Dict[str, Any]) -> str:
        """Extract data patterns for LLM context."""
        patterns = []
        if "text_complexity" in features:
            complexity = features["text_complexity"]
            if complexity > 0.7:
                patterns.append("High text complexity detected")
            elif complexity < 0.3:
                patterns.append("Low text complexity detected")

        if "data_size" in features:
            size = features["data_size"]
            if size > 1000:
                patterns.append("Large dataset detected")
            elif size < 100:
                patterns.append("Small dataset detected")

        return "; ".join(patterns) if patterns else "No significant patterns detected"

    def extract_optimization_opportunities(
        self, learning_results: Dict[str, Any]
    ) -> str:
        """Extract optimization opportunities for LLM context."""
        opportunities = []
        if "performance_gap" in learning_results:
            gap = learning_results["performance_gap"]
            if gap > 0.1:
                opportunities.append(f"Significant performance gap: {gap:.2f}")

        if "parameter_sensitivity" in learning_results:
            sensitivity = learning_results["parameter_sensitivity"]
            high_sensitivity = [
                param for param, sens in sensitivity.items() if sens > 0.5
            ]
            if high_sensitivity:
                opportunities.append(
                    f"High sensitivity parameters: {', '.join(high_sensitivity)}"
                )

        return (
            "; ".join(opportunities)
            if opportunities
            else "No major optimization opportunities identified"
        )

    def generate_parameter_recommendations(
        self, features: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Fallback method for parameter recommendations without LLM."""
        recommendations = []
        for param, value in features.items():
            if param in self.parameter_ranges:
                recommendations.append(
                    {
                        "parameter": param,
                        "recommended_value": value,
                        "reasoning": f"Based on current data characteristics",
                        "expected_impact": "medium",
                        "confidence": "medium",
                    }
                )

        return {
            "recommendations": recommendations,
            "overall_strategy": "Conservative optimization based on current patterns",
            "implementation_priority": [rec["parameter"] for rec in recommendations],
        }

    def generate_learning_insights(self, learning_results: Dict[str, Any]) -> str:
        """Fallback method for learning insights without LLM."""
        insights = []
        if "models_updated" in learning_results:
            insights.append(
                f"Updated {learning_results['models_updated']} learning models"
            )
        if "performance_gap" in learning_results:
            insights.append(
                f"Performance gap: {learning_results['performance_gap']:.2f}"
            )

        return "; ".join(insights) if insights else "Learning completed successfully"
