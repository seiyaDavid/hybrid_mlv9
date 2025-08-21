"""
Quality Assurance Agent for ML Analysis System

This agent validates data quality and analysis results, ensuring accuracy,
consistency, and reliability of the ML analysis pipeline outputs.
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from .base_agent import BaseAgent


class QualityAssuranceAgent(BaseAgent):
    """
    Quality Assurance Agent that validates data quality and analysis results.
    
    Responsibilities:
    - Validate input data quality and completeness
    - Check clustering results for consistency
    - Verify classification accuracy and coverage
    - Monitor analysis pipeline outputs
    - Generate quality reports and recommendations
    """
    
    def __init__(self, bedrock_client=None, claude_model_id=None, config: Optional[Dict[str, Any]] = None):
        """Initialize the Quality Assurance Agent."""
        super().__init__("QualityAssurance", config)
        
        # LLM integration
        self.bedrock_client = bedrock_client
        self.claude_model_id = claude_model_id
        
        # Quality thresholds and rules
        self.quality_thresholds = {
            'min_data_completeness': 0.95,  # 95% of data should be complete
            'max_missing_values': 0.05,      # Max 5% missing values
            'min_cluster_size': 2,           # Minimum cluster size
            'max_noise_ratio': 0.3,          # Max 30% noise points
            'min_silhouette_score': 0.1,     # Minimum silhouette score
            'max_duplicate_ratio': 0.1,      # Max 10% duplicate texts
            'min_classification_coverage': 0.9  # 90% of records should be classified
        }
        
        self.quality_checks = {
            'data_quality': [],
            'clustering_quality': [],
            'classification_quality': [],
            'overall_quality': []
        }
        
    def process(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process analysis data and perform quality assurance checks.
        
        Args:
            analysis_data: Dictionary containing analysis results and data
            
        Returns:
            Dictionary with quality assessment results
        """
        start_time = pd.Timestamp.now()
        
        try:
            self.logger.info("Starting quality assurance assessment")
            
            # Validate input
            if not self.validate_input(analysis_data):
                raise ValueError("Invalid analysis data provided")
            
            # Perform quality checks
            quality_results = {
                'data_quality': self.check_data_quality(analysis_data),
                'clustering_quality': self.check_clustering_quality(analysis_data),
                'classification_quality': self.check_classification_quality(analysis_data),
                'overall_quality': self.assess_overall_quality(analysis_data)
            }
            
            # Generate quality report with LLM
            quality_report = self.generate_quality_report_with_llm(quality_results, analysis_data)
            
            # Calculate quality score
            overall_score = self.calculate_quality_score(quality_results)
            
            # Generate recommendations with LLM
            recommendations = self.generate_recommendations_with_llm(quality_results, analysis_data)
            
            duration = (pd.Timestamp.now() - start_time).total_seconds()
            self.log_operation("quality_assessment", True, duration)
            
            return {
                'status': 'completed',
                'quality_score': overall_score,
                'quality_results': quality_results,
                'quality_report': quality_report,
                'recommendations': recommendations,
                'duration': duration
            }
            
        except Exception as e:
            duration = (pd.Timestamp.now() - start_time).total_seconds()
            self.log_operation("quality_assessment", False, duration)
            self.logger.error(f"Quality assessment failed: {e}")
            
            return {
                'status': 'failed',
                'error': str(e),
                'duration': duration
            }
    
    def validate_input(self, analysis_data: Dict[str, Any]) -> bool:
        """Validate the analysis data structure."""
        required_keys = ['datasets', 'clustering_results', 'classification_results']
        
        for key in required_keys:
            if key not in analysis_data:
                self.logger.error(f"Missing required key: {key}")
                return False
        
        return True
    
    def check_data_quality(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check the quality of input datasets."""
        results = {
            'completeness': {},
            'consistency': {},
            'duplicates': {},
            'data_types': {},
            'overall_score': 0.0
        }
        
        datasets = analysis_data.get('datasets', {})
        
        for dataset_name, dataset in datasets.items():
            if isinstance(dataset, pd.DataFrame):
                # Check completeness
                completeness = self.check_data_completeness(dataset)
                results['completeness'][dataset_name] = completeness
                
                # Check for duplicates
                duplicates = self.check_duplicates(dataset)
                results['duplicates'][dataset_name] = duplicates
                
                # Check data types
                data_types = self.check_data_types(dataset)
                results['data_types'][dataset_name] = data_types
                
                # Check consistency
                consistency = self.check_data_consistency(dataset)
                results['consistency'][dataset_name] = consistency
        
        # Calculate overall data quality score
        results['overall_score'] = self.calculate_data_quality_score(results)
        
        return results
    
    def check_data_completeness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check data completeness for a dataset."""
        total_rows = len(df)
        missing_counts = df.isnull().sum()
        missing_ratio = missing_counts / total_rows
        
        completeness_score = 1 - missing_ratio.mean()
        
        return {
            'total_rows': total_rows,
            'missing_counts': missing_counts.to_dict(),
            'missing_ratio': missing_ratio.to_dict(),
            'completeness_score': completeness_score,
            'passes_threshold': completeness_score >= self.quality_thresholds['min_data_completeness']
        }
    
    def check_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for duplicate records."""
        total_rows = len(df)
        duplicate_count = df.duplicated().sum()
        duplicate_ratio = duplicate_count / total_rows
        
        return {
            'total_rows': total_rows,
            'duplicate_count': duplicate_count,
            'duplicate_ratio': duplicate_ratio,
            'passes_threshold': duplicate_ratio <= self.quality_thresholds['max_duplicate_ratio']
        }
    
    def check_data_types(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check data types and their appropriateness."""
        data_types = df.dtypes.to_dict()
        
        # Check for mixed data types in object columns
        mixed_types = {}
        for col in df.select_dtypes(include=['object']).columns:
            unique_types = df[col].apply(type).nunique()
            if unique_types > 1:
                mixed_types[col] = unique_types
        
        return {
            'data_types': data_types,
            'mixed_types': mixed_types,
            'has_mixed_types': len(mixed_types) > 0
        }
    
    def check_data_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check data consistency across columns."""
        consistency_issues = []
        
        # Check for logical inconsistencies
        if 'date' in df.columns and 'priority' in df.columns:
            # Example: Check if high priority issues have recent dates
            pass
        
        return {
            'consistency_issues': consistency_issues,
            'is_consistent': len(consistency_issues) == 0
        }
    
    def check_clustering_quality(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check the quality of clustering results."""
        results = {
            'cluster_sizes': {},
            'noise_ratio': {},
            'silhouette_scores': {},
            'cluster_distribution': {},
            'overall_score': 0.0
        }
        
        clustering_results = analysis_data.get('clustering_results', {})
        
        for dataset_name, cluster_data in clustering_results.items():
            if 'clusters' in cluster_data:
                clusters = cluster_data['clusters']
                
                # Check cluster sizes
                cluster_sizes = self.analyze_cluster_sizes(clusters)
                results['cluster_sizes'][dataset_name] = cluster_sizes
                
                # Check noise ratio
                noise_ratio = self.calculate_noise_ratio(clusters)
                results['noise_ratio'][dataset_name] = noise_ratio
                
                # Check silhouette score if available
                if 'silhouette_score' in cluster_data:
                    silhouette_score = cluster_data['silhouette_score']
                    results['silhouette_scores'][dataset_name] = {
                        'score': silhouette_score,
                        'passes_threshold': silhouette_score >= self.quality_thresholds['min_silhouette_score']
                    }
                
                # Check cluster distribution
                cluster_distribution = self.analyze_cluster_distribution(clusters)
                results['cluster_distribution'][dataset_name] = cluster_distribution
        
        # Calculate overall clustering quality score
        results['overall_score'] = self.calculate_clustering_quality_score(results)
        
        return results
    
    def analyze_cluster_sizes(self, clusters: np.ndarray) -> Dict[str, Any]:
        """Analyze cluster sizes and distribution."""
        unique_clusters, counts = np.unique(clusters, return_counts=True)
        
        # Filter out noise (-1)
        valid_clusters = unique_clusters[unique_clusters != -1]
        valid_counts = counts[unique_clusters != -1]
        
        if len(valid_clusters) == 0:
            return {
                'total_clusters': 0,
                'min_size': 0,
                'max_size': 0,
                'avg_size': 0,
                'small_clusters': 0,
                'passes_threshold': False
            }
        
        min_size = valid_counts.min()
        max_size = valid_counts.max()
        avg_size = valid_counts.mean()
        small_clusters = (valid_counts < self.quality_thresholds['min_cluster_size']).sum()
        
        return {
            'total_clusters': len(valid_clusters),
            'min_size': min_size,
            'max_size': max_size,
            'avg_size': avg_size,
            'small_clusters': small_clusters,
            'passes_threshold': min_size >= self.quality_thresholds['min_cluster_size']
        }
    
    def calculate_noise_ratio(self, clusters: np.ndarray) -> Dict[str, Any]:
        """Calculate the ratio of noise points."""
        total_points = len(clusters)
        noise_points = (clusters == -1).sum()
        noise_ratio = noise_points / total_points
        
        return {
            'total_points': total_points,
            'noise_points': noise_points,
            'noise_ratio': noise_ratio,
            'passes_threshold': noise_ratio <= self.quality_thresholds['max_noise_ratio']
        }
    
    def analyze_cluster_distribution(self, clusters: np.ndarray) -> Dict[str, Any]:
        """Analyze the distribution of cluster sizes."""
        unique_clusters, counts = np.unique(clusters, return_counts=True)
        
        # Filter out noise
        valid_clusters = unique_clusters[unique_clusters != -1]
        valid_counts = counts[unique_clusters != -1]
        
        if len(valid_counts) == 0:
            return {
                'distribution': 'no_valid_clusters',
                'balance_score': 0.0
            }
        
        # Calculate balance score (how evenly distributed clusters are)
        balance_score = 1 - (valid_counts.std() / valid_counts.mean()) if valid_counts.mean() > 0 else 0
        
        return {
            'distribution': 'balanced' if balance_score > 0.7 else 'unbalanced',
            'balance_score': balance_score
        }
    
    def check_classification_quality(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check the quality of classification results."""
        results = {
            'coverage': {},
            'themes_distribution': {},
            'classification_consistency': {},
            'overall_score': 0.0
        }
        
        classification_results = analysis_data.get('classification_results', {})
        
        for dataset_name, class_data in classification_results.items():
            if 'themes' in class_data:
                themes = class_data['themes']
                
                # Check classification coverage
                coverage = self.check_classification_coverage(themes)
                results['coverage'][dataset_name] = coverage
                
                # Check themes distribution
                themes_distribution = self.analyze_themes_distribution(themes)
                results['themes_distribution'][dataset_name] = themes_distribution
                
                # Check classification consistency
                consistency = self.check_classification_consistency(themes)
                results['classification_consistency'][dataset_name] = consistency
        
        # Calculate overall classification quality score
        results['overall_score'] = self.calculate_classification_quality_score(results)
        
        return results
    
    def check_classification_coverage(self, themes: Dict[str, str]) -> Dict[str, Any]:
        """Check the coverage of classification results."""
        total_clusters = len(themes)
        classified_clusters = len([t for t in themes.values() if t and t != 'Unknown'])
        coverage_ratio = classified_clusters / total_clusters if total_clusters > 0 else 0
        
        return {
            'total_clusters': total_clusters,
            'classified_clusters': classified_clusters,
            'coverage_ratio': coverage_ratio,
            'passes_threshold': coverage_ratio >= self.quality_thresholds['min_classification_coverage']
        }
    
    def analyze_themes_distribution(self, themes: Dict[str, str]) -> Dict[str, Any]:
        """Analyze the distribution of themes."""
        theme_counts = {}
        for theme in themes.values():
            if theme and theme != 'Unknown':
                theme_counts[theme] = theme_counts.get(theme, 0) + 1
        
        if not theme_counts:
            return {
                'unique_themes': 0,
                'theme_diversity': 0.0,
                'most_common_theme': None
            }
        
        unique_themes = len(theme_counts)
        total_classifications = sum(theme_counts.values())
        theme_diversity = unique_themes / total_classifications if total_classifications > 0 else 0
        most_common_theme = max(theme_counts, key=theme_counts.get)
        
        return {
            'unique_themes': unique_themes,
            'theme_diversity': theme_diversity,
            'most_common_theme': most_common_theme,
            'theme_counts': theme_counts
        }
    
    def check_classification_consistency(self, themes: Dict[str, str]) -> Dict[str, Any]:
        """Check the consistency of classification results."""
        # Check for duplicate themes that might indicate inconsistency
        theme_counts = {}
        for theme in themes.values():
            if theme and theme != 'Unknown':
                theme_counts[theme] = theme_counts.get(theme, 0) + 1
        
        # Calculate consistency score based on theme distribution
        if not theme_counts:
            consistency_score = 0.0
        else:
            # Higher score for more balanced distribution
            total = sum(theme_counts.values())
            proportions = [count / total for count in theme_counts.values()]
            consistency_score = 1 - np.std(proportions)
        
        return {
            'consistency_score': consistency_score,
            'is_consistent': consistency_score > 0.5
        }
    
    def assess_overall_quality(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Assess the overall quality of the analysis."""
        # This would combine all quality metrics into an overall assessment
        return {
            'data_quality_score': 0.0,  # Would be calculated from data quality results
            'clustering_quality_score': 0.0,  # Would be calculated from clustering results
            'classification_quality_score': 0.0,  # Would be calculated from classification results
            'overall_quality_score': 0.0,  # Combined score
            'quality_level': 'unknown'  # poor, fair, good, excellent
        }
    
    def calculate_quality_score(self, quality_results: Dict[str, Any]) -> float:
        """Calculate overall quality score from all quality checks."""
        scores = []
        
        if 'data_quality' in quality_results:
            scores.append(quality_results['data_quality'].get('overall_score', 0.0))
        
        if 'clustering_quality' in quality_results:
            scores.append(quality_results['clustering_quality'].get('overall_score', 0.0))
        
        if 'classification_quality' in quality_results:
            scores.append(quality_results['classification_quality'].get('overall_score', 0.0))
        
        return np.mean(scores) if scores else 0.0
    
    def calculate_data_quality_score(self, data_quality_results: Dict[str, Any]) -> float:
        """Calculate data quality score."""
        scores = []
        
        # Completeness scores
        for dataset_completeness in data_quality_results['completeness'].values():
            scores.append(dataset_completeness['completeness_score'])
        
        # Duplicate scores
        for dataset_duplicates in data_quality_results['duplicates'].values():
            scores.append(1 - dataset_duplicates['duplicate_ratio'])
        
        return np.mean(scores) if scores else 0.0
    
    def calculate_clustering_quality_score(self, clustering_quality_results: Dict[str, Any]) -> float:
        """Calculate clustering quality score."""
        scores = []
        
        # Cluster size scores
        for dataset_sizes in clustering_quality_results['cluster_sizes'].values():
            scores.append(1.0 if dataset_sizes['passes_threshold'] else 0.5)
        
        # Noise ratio scores
        for dataset_noise in clustering_quality_results['noise_ratio'].values():
            scores.append(1.0 if dataset_noise['passes_threshold'] else 0.5)
        
        # Silhouette scores
        for dataset_silhouette in clustering_quality_results['silhouette_scores'].values():
            scores.append(dataset_silhouette['score'])
        
        return np.mean(scores) if scores else 0.0
    
    def calculate_classification_quality_score(self, classification_quality_results: Dict[str, Any]) -> float:
        """Calculate classification quality score."""
        scores = []
        
        # Coverage scores
        for dataset_coverage in classification_quality_results['coverage'].values():
            scores.append(dataset_coverage['coverage_ratio'])
        
        # Consistency scores
        for dataset_consistency in classification_quality_results['classification_consistency'].values():
            scores.append(dataset_consistency['consistency_score'])
        
        return np.mean(scores) if scores else 0.0
    
    def generate_quality_report(self, quality_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive quality report."""
        return {
            'summary': {
                'overall_score': self.calculate_quality_score(quality_results),
                'data_quality_score': quality_results.get('data_quality', {}).get('overall_score', 0.0),
                'clustering_quality_score': quality_results.get('clustering_quality', {}).get('overall_score', 0.0),
                'classification_quality_score': quality_results.get('classification_quality', {}).get('overall_score', 0.0)
            },
            'detailed_results': quality_results,
            'timestamp': pd.Timestamp.now().isoformat()
        }

    def generate_quality_report_with_llm(self, quality_results: Dict[str, Any], analysis_data: Dict[str, Any]) -> str:
        """Generate a human-like quality report using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_quality_report(quality_results)
        
        try:
            # Prepare context for LLM
            context = {
                'quality_score': self.calculate_quality_score(quality_results),
                'data_quality_issues': self.extract_quality_issues(quality_results),
                'dataset_info': self.extract_dataset_info(analysis_data),
                'quality_metrics': self.extract_quality_metrics(quality_results)
            }
            
            prompt = f"""You are an expert data quality analyst. Generate a comprehensive, human-like quality assessment report for an ML analysis pipeline.

**Quality Assessment Context:**
- Overall Quality Score: {context['quality_score']:.2f}/1.0
- Dataset Information: {context['dataset_info']}
- Quality Metrics: {json.dumps(context['quality_metrics'], indent=2)}

**Quality Issues Found:**
{context['data_quality_issues']}

**Task:** Write a professional, conversational quality report that:
1. Explains the overall quality assessment in human terms
2. Highlights key quality strengths and weaknesses
3. Explains the business impact of quality issues
4. Provides context about what the quality scores mean
5. Sounds like it was written by an experienced data quality analyst

Write in a professional but conversational tone, as if explaining to a business stakeholder who needs to understand data quality implications."""

            # Generate LLM response
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 800,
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
                return self.generate_quality_report(quality_results)
                
        except Exception as e:
            self.logger.error(f"LLM quality report generation failed: {e}")
            return self.generate_quality_report(quality_results)

    def generate_recommendations_with_llm(self, quality_results: Dict[str, Any], analysis_data: Dict[str, Any]) -> List[str]:
        """Generate human-like quality improvement recommendations using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_recommendations(quality_results)
        
        try:
            # Prepare context for LLM
            context = {
                'quality_score': self.calculate_quality_score(quality_results),
                'quality_issues': self.extract_quality_issues(quality_results),
                'dataset_info': self.extract_dataset_info(analysis_data)
            }
            
            prompt = f"""You are an expert data quality consultant. Generate actionable, human-like recommendations for improving data quality based on the assessment results.

**Quality Assessment:**
- Overall Quality Score: {context['quality_score']:.2f}/1.0
- Dataset Information: {context['dataset_info']}

**Quality Issues Identified:**
{context['quality_issues']}

**Task:** Generate 5-7 specific, actionable recommendations that:
1. Address the specific quality issues found
2. Are practical and implementable
3. Explain the business value of each recommendation
4. Are written in clear, professional language
5. Sound like advice from an experienced consultant

Format each recommendation as a clear, actionable statement with brief explanation of impact."""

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
                # Parse recommendations from LLM response
                llm_response = response_body["content"][0]["text"]
                recommendations = self.parse_recommendations_from_llm(llm_response)
                return recommendations if recommendations else self.generate_recommendations(quality_results)
            else:
                return self.generate_recommendations(quality_results)
                
        except Exception as e:
            self.logger.error(f"LLM recommendations generation failed: {e}")
            return self.generate_recommendations(quality_results)

    def explain_quality_issue_with_llm(self, issue_type: str, issue_details: Dict[str, Any], impact: str) -> str:
        """Use LLM to explain quality issues in human terms."""
        if not self.bedrock_client or not self.claude_model_id:
            return f"Quality issue: {issue_type} - {impact}"
        
        try:
            prompt = f"""You are an expert data quality analyst. Explain a data quality issue in clear, human terms that a business stakeholder can understand.

**Issue Type:** {issue_type}
**Issue Details:** {json.dumps(issue_details, indent=2)}
**Business Impact:** {impact}

**Task:** Write a brief, conversational explanation that:
1. Explains what the quality issue means in simple terms
2. Describes why it matters for business operations
3. Provides context about potential consequences
4. Sounds like it was written by a knowledgeable analyst
5. Is professional but accessible

Keep it concise (2-3 sentences) and focus on business implications."""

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
                return f"Quality issue: {issue_type} - {impact}"
                
        except Exception as e:
            self.logger.error(f"LLM quality issue explanation failed: {e}")
            return f"Quality issue: {issue_type} - {impact}"

    def extract_quality_issues(self, quality_results: Dict[str, Any]) -> str:
        """Extract quality issues for LLM context."""
        issues = []
        for category, results in quality_results.items():
            if isinstance(results, dict) and 'issues' in results:
                for issue in results['issues']:
                    issues.append(f"- {category}: {issue}")
        return "\n".join(issues) if issues else "No significant quality issues found"

    def extract_dataset_info(self, analysis_data: Dict[str, Any]) -> str:
        """Extract dataset information for LLM context."""
        info = []
        if 'snow_df' in analysis_data and analysis_data['snow_df'] is not None:
            snow_shape = analysis_data['snow_df'].shape
            info.append(f"ServiceNow data: {snow_shape[0]} records, {snow_shape[1]} columns")
        if 'dq_df' in analysis_data and analysis_data['dq_df'] is not None:
            dq_shape = analysis_data['dq_df'].shape
            info.append(f"Data Quality data: {dq_shape[0]} records, {dq_shape[1]} columns")
        return "; ".join(info) if info else "Dataset information not available"

    def extract_quality_metrics(self, quality_results: Dict[str, Any]) -> Dict[str, Any]:
        """Extract quality metrics for LLM context."""
        metrics = {}
        for category, results in quality_results.items():
            if isinstance(results, dict):
                metrics[category] = {
                    'score': results.get('score', 0),
                    'status': results.get('status', 'unknown'),
                    'issues_count': len(results.get('issues', []))
                }
        return metrics

    def parse_recommendations_from_llm(self, llm_response: str) -> List[str]:
        """Parse recommendations from LLM response."""
        # Simple parsing - split by lines and clean up
        lines = llm_response.strip().split('\n')
        recommendations = []
        for line in lines:
            line = line.strip()
            if line and (line.startswith('-') or line.startswith('•') or line[0].isdigit()):
                # Clean up the recommendation
                clean_rec = line.lstrip('-•0123456789. ')
                if clean_rec and len(clean_rec) > 10:  # Minimum meaningful length
                    recommendations.append(clean_rec)
        return recommendations[:7]  # Limit to 7 recommendations

    def generate_quality_report(self, quality_results: Dict[str, Any]) -> str:
        """Fallback method for quality report without LLM."""
        overall_score = self.calculate_quality_score(quality_results)
        return f"Quality assessment completed with overall score: {overall_score:.2f}/1.0"

    def generate_recommendations(self, quality_results: Dict[str, Any]) -> List[str]:
        """Fallback method for recommendations without LLM."""
        recommendations = []
        
        # Data quality recommendations
        data_quality = quality_results.get('data_quality', {})
        if data_quality.get('overall_score', 0.0) < 0.8:
            recommendations.append("Consider improving data completeness and reducing duplicates")
        
        # Clustering quality recommendations
        clustering_quality = quality_results.get('clustering_quality', {})
        if clustering_quality.get('overall_score', 0.0) < 0.7:
            recommendations.append("Consider adjusting clustering parameters to improve cluster quality")
        
        # Classification quality recommendations
        classification_quality = quality_results.get('classification_quality', {})
        if classification_quality.get('overall_score', 0.0) < 0.8:
            recommendations.append("Consider improving classification coverage and consistency")
        
        if not recommendations:
            recommendations.append("Quality assessment passed all thresholds")
        
        return recommendations
