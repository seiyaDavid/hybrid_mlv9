"""
Insight Generation Agent for ML Analysis System

This agent generates actionable insights from analysis results, identifying
patterns, trends, and recommendations for data quality improvement.
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from .base_agent import BaseAgent


class InsightGenerationAgent(BaseAgent):
    """
    Insight Generation Agent that creates actionable insights from analysis results.
    
    Responsibilities:
    - Identify patterns and trends in data quality issues
    - Generate actionable recommendations
    - Create business insights and reports
    - Prioritize issues based on impact and frequency
    - Provide root cause analysis
    """
    
    def __init__(self, bedrock_client=None, claude_model_id=None, config: Optional[Dict[str, Any]] = None):
        """Initialize the Insight Generation Agent."""
        super().__init__("InsightGeneration", config)
        
        # LLM integration
        self.bedrock_client = bedrock_client
        self.claude_model_id = claude_model_id
        
        # Insight generation configuration
        self.insight_config = {
            'min_issue_frequency': 2,  # Minimum frequency for pattern detection
            'high_priority_threshold': 0.8,  # Threshold for high priority issues
            'trend_analysis_window': 30,  # Days for trend analysis
            'max_insights_per_category': 10,  # Maximum insights per category
            'confidence_threshold': 0.7  # Minimum confidence for insights
        }
        
        # Insight categories
        self.insight_categories = {
            'data_quality_patterns': [],
            'temporal_trends': [],
            'user_behavior': [],
            'system_issues': [],
            'business_impact': [],
            'recommendations': []
        }
        
        # Historical insights for trend analysis
        self.historical_insights = []
        
    def process(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process analysis data and generate actionable insights.
        
        Args:
            analysis_data: Dictionary containing analysis results and data
            
        Returns:
            Dictionary with generated insights and recommendations
        """
        start_time = datetime.now()
        
        try:
            self.logger.info("Starting insight generation process")
            
            # Validate input
            if not self.validate_analysis_data(analysis_data):
                raise ValueError("Invalid analysis data provided")
            
            # Generate insights for each category
            insights = {
                'data_quality_patterns': self.generate_data_quality_insights(analysis_data),
                'temporal_trends': self.generate_temporal_insights(analysis_data),
                'user_behavior': self.generate_user_behavior_insights(analysis_data),
                'system_issues': self.generate_system_insights(analysis_data),
                'business_impact': self.generate_business_impact_insights(analysis_data),
                'recommendations': self.generate_recommendations(analysis_data)
            }
            
            # Prioritize insights
            prioritized_insights = self.prioritize_insights(insights)
            
            # Generate executive summary with LLM
            executive_summary = self.generate_executive_summary_with_llm(prioritized_insights, analysis_data)
            
            # Create insight report with LLM
            insight_report = self.create_insight_report_with_llm(prioritized_insights, executive_summary, analysis_data)
            
            # Update historical insights
            self.update_historical_insights(insights)
            
            duration = (datetime.now() - start_time).total_seconds()
            self.log_operation("insight_generation", True, duration)
            
            return {
                'status': 'completed',
                'insights': prioritized_insights,
                'executive_summary': executive_summary,
                'insight_report': insight_report,
                'priority_insights': self.get_top_priority_insights(prioritized_insights),
                'duration': duration
            }
            
        except Exception as e:
            duration = (datetime.now() - start_time).total_seconds()
            self.log_operation("insight_generation", False, duration)
            self.logger.error(f"Insight generation failed: {e}")
            
            return {
                'status': 'failed',
                'error': str(e),
                'duration': duration
            }
    
    def validate_analysis_data(self, analysis_data: Dict[str, Any]) -> bool:
        """Validate the analysis data structure."""
        required_keys = ['datasets', 'clustering_results', 'classification_results']
        
        for key in required_keys:
            if key not in analysis_data:
                self.logger.error(f"Missing required key: {key}")
                return False
        
        return True
    
    def generate_data_quality_insights(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate insights about data quality patterns."""
        insights = []
        
        datasets = analysis_data.get('datasets', {})
        clustering_results = analysis_data.get('clustering_results', {})
        classification_results = analysis_data.get('classification_results', {})
        
        # Analyze data quality issues by cluster
        for dataset_name, cluster_data in clustering_results.items():
            if 'clusters' in cluster_data and dataset_name in datasets:
                df = datasets[dataset_name]
                clusters = cluster_data['clusters']
                
                # Find clusters with high data quality issues
                if 'data_quality_related' in df.columns:
                    dq_issues = df[df['data_quality_related'] == 'Yes']
                    cluster_dq_counts = dq_issues.groupby(clusters).size()
                    
                    # Identify problematic clusters
                    high_dq_clusters = cluster_dq_counts[cluster_dq_counts >= self.insight_config['min_issue_frequency']]
                    
                    for cluster_id, issue_count in high_dq_clusters.items():
                        if cluster_id != -1:  # Skip noise
                            cluster_data_subset = df[clusters == cluster_id]
                            
                            insight = {
                                'type': 'data_quality_pattern',
                                'title': f'High Data Quality Issues in {dataset_name} Cluster {cluster_id}',
                                'description': f'Cluster {cluster_id} contains {issue_count} data quality issues',
                                'severity': 'high' if issue_count > 5 else 'medium',
                                'confidence': min(0.9, issue_count / len(cluster_data_subset)),
                                'cluster_id': cluster_id,
                                'dataset': dataset_name,
                                'issue_count': issue_count,
                                'total_records': len(cluster_data_subset),
                                'recommendation': f'Investigate and resolve data quality issues in {dataset_name} cluster {cluster_id}'
                            }
                            insights.append(insight)
        
        return insights[:self.insight_config['max_insights_per_category']]
    
    def generate_temporal_insights(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate insights about temporal trends."""
        insights = []
        
        datasets = analysis_data.get('datasets', {})
        
        for dataset_name, df in datasets.items():
            if 'date' in df.columns and 'data_quality_related' in df.columns:
                # Convert date column to datetime
                try:
                    df['date'] = pd.to_datetime(df['date'])
                    
                    # Analyze temporal patterns
                    dq_issues = df[df['data_quality_related'] == 'Yes']
                    
                    if len(dq_issues) > 0:
                        # Daily trend analysis
                        daily_issues = dq_issues.groupby(dq_issues['date'].dt.date).size()
                        
                        if len(daily_issues) > 1:
                            # Find peak days
                            peak_day = daily_issues.idxmax()
                            peak_count = daily_issues.max()
                            avg_daily_issues = daily_issues.mean()
                            
                            if peak_count > avg_daily_issues * 1.5:  # 50% above average
                                insight = {
                                    'type': 'temporal_trend',
                                    'title': f'Peak Data Quality Issues on {peak_day}',
                                    'description': f'Data quality issues peaked on {peak_day} with {peak_count} issues (vs {avg_daily_issues:.1f} average)',
                                    'severity': 'medium',
                                    'confidence': min(0.8, peak_count / avg_daily_issues),
                                    'dataset': dataset_name,
                                    'peak_date': str(peak_day),
                                    'peak_count': peak_count,
                                    'average_count': avg_daily_issues,
                                    'recommendation': f'Investigate what happened on {peak_day} that caused increased data quality issues'
                                }
                                insights.append(insight)
                        
                        # Weekly trend analysis
                        weekly_issues = dq_issues.groupby(dq_issues['date'].dt.isocalendar().week).size()
                        
                        if len(weekly_issues) > 2:
                            # Check for weekly patterns
                            most_common_week = weekly_issues.idxmax()
                            week_count = weekly_issues.max()
                            
                            insight = {
                                'type': 'temporal_trend',
                                'title': f'Weekly Pattern in Data Quality Issues',
                                'description': f'Week {most_common_week} has the highest data quality issues ({week_count} issues)',
                                'severity': 'low',
                                'confidence': 0.6,
                                'dataset': dataset_name,
                                'peak_week': most_common_week,
                                'week_count': week_count,
                                'recommendation': 'Monitor if this weekly pattern continues and investigate root causes'
                            }
                            insights.append(insight)
                
                except Exception as e:
                    self.logger.warning(f"Could not analyze temporal patterns for {dataset_name}: {e}")
        
        return insights[:self.insight_config['max_insights_per_category']]
    
    def generate_user_behavior_insights(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate insights about user behavior patterns."""
        insights = []
        
        datasets = analysis_data.get('datasets', {})
        
        for dataset_name, df in datasets.items():
            # Analyze user patterns in ServiceNow data
            if dataset_name == 'snow' and 'opened_by' in df.columns:
                user_issue_counts = df['opened_by'].value_counts()
                
                # Find users with most issues
                top_users = user_issue_counts.head(3)
                
                for user, count in top_users.items():
                    if count >= self.insight_config['min_issue_frequency']:
                        # Check if user has data quality issues
                        user_dq_issues = df[(df['opened_by'] == user) & (df['data_quality_related'] == 'Yes')]
                        dq_ratio = len(user_dq_issues) / count
                        
                        insight = {
                            'type': 'user_behavior',
                            'title': f'User {user} Has High Issue Volume',
                            'description': f'User {user} opened {count} issues ({dq_ratio:.1%} are data quality related)',
                            'severity': 'medium' if dq_ratio > 0.3 else 'low',
                            'confidence': min(0.8, count / 10),
                            'dataset': dataset_name,
                            'user': user,
                            'total_issues': count,
                            'dq_issues': len(user_dq_issues),
                            'dq_ratio': dq_ratio,
                            'recommendation': f'Provide training to {user} on data quality best practices' if dq_ratio > 0.3 else f'Monitor {user}\'s issue patterns'
                        }
                        insights.append(insight)
            
            # Analyze location patterns
            if 'location' in df.columns:
                location_issue_counts = df['location'].value_counts()
                
                # Find locations with most issues
                top_locations = location_issue_counts.head(3)
                
                for location, count in top_locations.items():
                    if count >= self.insight_config['min_issue_frequency']:
                        # Check if location has data quality issues
                        location_dq_issues = df[(df['location'] == location) & (df['data_quality_related'] == 'Yes')]
                        dq_ratio = len(location_dq_issues) / count
                        
                        insight = {
                            'type': 'user_behavior',
                            'title': f'Location {location} Has High Issue Volume',
                            'description': f'Location {location} reported {count} issues ({dq_ratio:.1%} are data quality related)',
                            'severity': 'medium' if dq_ratio > 0.3 else 'low',
                            'confidence': min(0.8, count / 10),
                            'dataset': dataset_name,
                            'location': location,
                            'total_issues': count,
                            'dq_issues': len(location_dq_issues),
                            'dq_ratio': dq_ratio,
                            'recommendation': f'Investigate data quality issues at {location}' if dq_ratio > 0.3 else f'Monitor {location} for emerging patterns'
                        }
                        insights.append(insight)
        
        return insights[:self.insight_config['max_insights_per_category']]
    
    def generate_system_insights(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate insights about system-level issues."""
        insights = []
        
        datasets = analysis_data.get('datasets', {})
        clustering_results = analysis_data.get('clustering_results', {})
        
        # Analyze cluster themes for system issues
        for dataset_name, cluster_data in clustering_results.items():
            if 'themes' in cluster_data:
                themes = cluster_data['themes']
                
                # Look for system-related themes
                system_keywords = ['system', 'infrastructure', 'network', 'server', 'database', 'api', 'integration']
                
                for cluster_id, theme in themes.items():
                    theme_lower = theme.lower()
                    
                    for keyword in system_keywords:
                        if keyword in theme_lower:
                            # Get cluster details
                            if dataset_name in datasets:
                                df = datasets[dataset_name]
                                if 'clusters' in cluster_data:
                                    clusters = cluster_data['clusters']
                                    cluster_size = (clusters == int(cluster_id)).sum()
                                    
                                    insight = {
                                        'type': 'system_issue',
                                        'title': f'System Issue Cluster: {theme}',
                                        'description': f'Cluster {cluster_id} contains {cluster_size} system-related issues with theme: {theme}',
                                        'severity': 'high' if cluster_size > 5 else 'medium',
                                        'confidence': min(0.9, cluster_size / 10),
                                        'dataset': dataset_name,
                                        'cluster_id': cluster_id,
                                        'theme': theme,
                                        'cluster_size': cluster_size,
                                        'keyword': keyword,
                                        'recommendation': f'Investigate and resolve system issues in cluster {cluster_id} ({theme})'
                                    }
                                    insights.append(insight)
                                    break
        
        # Analyze priority patterns
        for dataset_name, df in datasets.items():
            if 'priority' in df.columns:
                priority_dq_issues = df[df['data_quality_related'] == 'Yes']['priority'].value_counts()
                
                # Check if high priority issues have data quality problems
                high_priority_dq = priority_dq_issues.get('High', 0)
                if high_priority_dq > 0:
                    insight = {
                        'type': 'system_issue',
                        'title': 'High Priority Issues Have Data Quality Problems',
                        'description': f'{high_priority_dq} high priority issues have data quality problems',
                        'severity': 'high',
                        'confidence': 0.9,
                        'dataset': dataset_name,
                        'high_priority_dq_count': high_priority_dq,
                        'recommendation': 'Prioritize fixing data quality issues in high priority tickets'
                    }
                    insights.append(insight)
        
        return insights[:self.insight_config['max_insights_per_category']]
    
    def generate_business_impact_insights(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate insights about business impact."""
        insights = []
        
        datasets = analysis_data.get('datasets', {})
        
        # Calculate overall data quality impact
        total_issues = 0
        total_dq_issues = 0
        
        for dataset_name, df in datasets.items():
            if 'data_quality_related' in df.columns:
                total_issues += len(df)
                total_dq_issues += len(df[df['data_quality_related'] == 'Yes'])
        
        if total_issues > 0:
            dq_percentage = total_dq_issues / total_issues
            
            insight = {
                'type': 'business_impact',
                'title': f'Data Quality Issues Impact {dq_percentage:.1%} of All Issues',
                'description': f'{total_dq_issues} out of {total_issues} total issues are data quality related',
                'severity': 'high' if dq_percentage > 0.3 else 'medium' if dq_percentage > 0.1 else 'low',
                'confidence': 0.95,
                'total_issues': total_issues,
                'dq_issues': total_dq_issues,
                'dq_percentage': dq_percentage,
                'recommendation': f'Implement data quality improvement program to reduce {dq_percentage:.1%} data quality issues'
            }
            insights.append(insight)
        
        # Analyze impact by dataset
        for dataset_name, df in datasets.items():
            if 'data_quality_related' in df.columns:
                dataset_issues = len(df)
                dataset_dq_issues = len(df[df['data_quality_related'] == 'Yes'])
                
                if dataset_issues > 0:
                    dataset_dq_percentage = dataset_dq_issues / dataset_issues
                    
                    insight = {
                        'type': 'business_impact',
                        'title': f'{dataset_name.upper()} Dataset Has {dataset_dq_percentage:.1%} Data Quality Issues',
                        'description': f'{dataset_dq_issues} out of {dataset_issues} issues in {dataset_name} are data quality related',
                        'severity': 'high' if dataset_dq_percentage > 0.3 else 'medium' if dataset_dq_percentage > 0.1 else 'low',
                        'confidence': 0.9,
                        'dataset': dataset_name,
                        'dataset_issues': dataset_issues,
                        'dataset_dq_issues': dataset_dq_issues,
                        'dataset_dq_percentage': dataset_dq_percentage,
                        'recommendation': f'Focus data quality improvement efforts on {dataset_name} dataset'
                    }
                    insights.append(insight)
        
        return insights[:self.insight_config['max_insights_per_category']]
    
    def generate_recommendations(self, analysis_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate actionable recommendations based on all insights."""
        recommendations = []
        
        # Collect all insights to generate comprehensive recommendations
        all_insights = []
        for category, insights in self.insight_categories.items():
            all_insights.extend(insights)
        
        # Generate high-level recommendations
        high_severity_insights = [insight for insight in all_insights if insight.get('severity') == 'high']
        
        if high_severity_insights:
            recommendation = {
                'type': 'recommendation',
                'title': 'Immediate Action Required for High Severity Issues',
                'description': f'Found {len(high_severity_insights)} high severity issues requiring immediate attention',
                'severity': 'high',
                'confidence': 0.9,
                'high_severity_count': len(high_severity_insights),
                'recommendation': 'Prioritize resolution of high severity data quality issues immediately'
            }
            recommendations.append(recommendation)
        
        # Generate training recommendations
        user_insights = [insight for insight in all_insights if insight.get('type') == 'user_behavior']
        users_needing_training = [insight for insight in user_insights if insight.get('dq_ratio', 0) > 0.3]
        
        if users_needing_training:
            recommendation = {
                'type': 'recommendation',
                'title': 'User Training Required',
                'description': f'{len(users_needing_training)} users need data quality training',
                'severity': 'medium',
                'confidence': 0.8,
                'users_needing_training': len(users_needing_training),
                'recommendation': 'Implement data quality training program for identified users'
            }
            recommendations.append(recommendation)
        
        # Generate monitoring recommendations
        temporal_insights = [insight for insight in all_insights if insight.get('type') == 'temporal_trend']
        
        if temporal_insights:
            recommendation = {
                'type': 'recommendation',
                'title': 'Implement Temporal Monitoring',
                'description': f'Found {len(temporal_insights)} temporal patterns in data quality issues',
                'severity': 'medium',
                'confidence': 0.7,
                'temporal_patterns': len(temporal_insights),
                'recommendation': 'Implement automated monitoring for temporal patterns in data quality issues'
            }
            recommendations.append(recommendation)
        
        return recommendations[:self.insight_config['max_insights_per_category']]
    
    def prioritize_insights(self, insights: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
        """Prioritize insights based on severity and confidence."""
        prioritized_insights = {}
        
        for category, category_insights in insights.items():
            # Sort by severity (high > medium > low) and confidence
            severity_order = {'high': 3, 'medium': 2, 'low': 1}
            
            sorted_insights = sorted(
                category_insights,
                key=lambda x: (severity_order.get(x.get('severity', 'low'), 1), x.get('confidence', 0)),
                reverse=True
            )
            
            # Filter by confidence threshold
            filtered_insights = [
                insight for insight in sorted_insights
                if insight.get('confidence', 0) >= self.insight_config['confidence_threshold']
            ]
            
            prioritized_insights[category] = filtered_insights
        
        return prioritized_insights
    
    def generate_executive_summary(self, prioritized_insights: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Generate an executive summary of all insights."""
        total_insights = sum(len(insights) for insights in prioritized_insights.values())
        
        # Count by severity
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}
        for category_insights in prioritized_insights.values():
            for insight in category_insights:
                severity = insight.get('severity', 'low')
                severity_counts[severity] += 1
        
        # Top recommendations
        top_recommendations = []
        for insight in prioritized_insights.get('recommendations', []):
            if insight.get('severity') == 'high':
                top_recommendations.append(insight.get('recommendation', ''))
        
        return {
            'total_insights': total_insights,
            'severity_distribution': severity_counts,
            'top_recommendations': top_recommendations[:3],
            'overall_severity': 'high' if severity_counts['high'] > 0 else 'medium' if severity_counts['medium'] > 0 else 'low',
            'generated_at': datetime.now().isoformat()
        }
    
    def create_insight_report(self, prioritized_insights: Dict[str, List[Dict[str, Any]]], 
                            executive_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Create a comprehensive insight report."""
        return {
            'executive_summary': executive_summary,
            'detailed_insights': prioritized_insights,
            'report_metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_categories': len(prioritized_insights),
                'agent_version': '1.0.0'
            }
        }
    
    def update_historical_insights(self, current_insights: Dict[str, List[Dict[str, Any]]]):
        """Update historical insights for trend analysis."""
        historical_record = {
            'timestamp': datetime.now().isoformat(),
            'insights': current_insights,
            'total_insights': sum(len(insights) for insights in current_insights.values())
        }
        
        self.historical_insights.append(historical_record)
        
        # Keep only recent history
        cutoff_date = datetime.now() - timedelta(days=self.insight_config['trend_analysis_window'])
        self.historical_insights = [
            record for record in self.historical_insights
            if datetime.fromisoformat(record['timestamp']) > cutoff_date
        ]
    
    def get_insight_trends(self) -> Dict[str, Any]:
        """Analyze trends in insights over time."""
        if len(self.historical_insights) < 2:
            return {'status': 'insufficient_data'}
        
        # Analyze trends in insight counts
        insight_counts = [record['total_insights'] for record in self.historical_insights]
        
        if len(insight_counts) > 1:
            trend = 'increasing' if insight_counts[-1] > insight_counts[0] else 'decreasing'
        else:
            trend = 'stable'
        
        return {
            'trend': trend,
            'current_count': insight_counts[-1] if insight_counts else 0,
            'average_count': np.mean(insight_counts) if insight_counts else 0,
            'data_points': len(insight_counts)
        }

    def generate_executive_summary_with_llm(self, prioritized_insights: Dict[str, Any], analysis_data: Dict[str, Any]) -> str:
        """Generate a human-like executive summary using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_executive_summary(prioritized_insights)
        
        try:
            # Prepare context for LLM
            context = {
                'top_insights': self.extract_top_insights_for_llm(prioritized_insights),
                'business_impact': self.extract_business_impact_for_llm(prioritized_insights),
                'data_overview': self.extract_data_overview_for_llm(analysis_data),
                'key_recommendations': self.extract_key_recommendations_for_llm(prioritized_insights)
            }
            
            prompt = f"""You are an expert business analyst and data scientist. Generate a compelling, human-like executive summary for a data quality analysis report that would be presented to senior management.

**Data Overview:**
{context['data_overview']}

**Top Insights:**
{context['top_insights']}

**Business Impact:**
{context['business_impact']}

**Key Recommendations:**
{context['key_recommendations']}

**Task:** Write a professional, executive-level summary that:
1. Captures the most important findings in business terms
2. Highlights the strategic implications for the organization
3. Provides clear, actionable next steps
4. Uses language appropriate for C-level executives
5. Balances technical accuracy with business relevance
6. Sounds like it was written by an experienced business analyst

Write in a confident, professional tone that demonstrates deep understanding of both the technical analysis and business implications."""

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
                return self.generate_executive_summary(prioritized_insights)
                
        except Exception as e:
            self.logger.error(f"LLM executive summary generation failed: {e}")
            return self.generate_executive_summary(prioritized_insights)

    def create_insight_report_with_llm(self, prioritized_insights: Dict[str, Any], executive_summary: str, analysis_data: Dict[str, Any]) -> str:
        """Create a comprehensive insight report using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.create_insight_report(prioritized_insights, executive_summary)
        
        try:
            # Prepare context for LLM
            context = {
                'executive_summary': executive_summary,
                'detailed_insights': self.extract_detailed_insights_for_llm(prioritized_insights),
                'data_context': self.extract_data_context_for_llm(analysis_data),
                'trend_analysis': self.extract_trend_analysis_for_llm(prioritized_insights)
            }
            
            prompt = f"""You are an expert data analyst and business consultant. Create a comprehensive, professional insight report based on data quality analysis results.

**Executive Summary:**
{context['executive_summary']}

**Detailed Insights:**
{context['detailed_insights']}

**Data Context:**
{context['data_context']}

**Trend Analysis:**
{context['trend_analysis']}

**Task:** Write a comprehensive insight report that:
1. Provides detailed analysis of each insight category
2. Explains the business implications of findings
3. Offers specific, actionable recommendations
4. Uses clear, professional language
5. Structures information logically for easy reading
6. Sounds like it was written by an experienced consultant

Organize the report with clear sections and use professional formatting. Focus on actionable insights that drive business value."""

            # Generate LLM response
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1200,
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
                return self.create_insight_report(prioritized_insights, executive_summary)
                
        except Exception as e:
            self.logger.error(f"LLM insight report creation failed: {e}")
            return self.create_insight_report(prioritized_insights, executive_summary)

    def explain_insight_with_llm(self, insight_type: str, insight_data: Dict[str, Any], impact: str) -> str:
        """Use LLM to explain insights in human terms."""
        if not self.bedrock_client or not self.claude_model_id:
            return f"Insight: {insight_type} - {impact}"
        
        try:
            prompt = f"""You are an expert business analyst. Explain a data insight in clear, human terms that a business stakeholder can understand and act upon.

**Insight Type:** {insight_type}
**Insight Data:** {json.dumps(insight_data, indent=2)}
**Business Impact:** {impact}

**Task:** Write a brief, conversational explanation that:
1. Explains what the insight means in business terms
2. Describes why it matters for the organization
3. Provides context about potential actions to take
4. Sounds like it was written by an experienced analyst
5. Is professional but accessible

Keep it concise (2-3 sentences) and focus on business value and actionability."""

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
                return f"Insight: {insight_type} - {impact}"
                
        except Exception as e:
            self.logger.error(f"LLM insight explanation failed: {e}")
            return f"Insight: {insight_type} - {impact}"

    def extract_top_insights_for_llm(self, prioritized_insights: Dict[str, Any]) -> str:
        """Extract top insights for LLM context."""
        top_insights = []
        for category, insights in prioritized_insights.items():
            if isinstance(insights, list) and insights:
                # Get top 3 insights from each category
                for i, insight in enumerate(insights[:3]):
                    if isinstance(insight, dict):
                        description = insight.get('description', str(insight))
                        priority = insight.get('priority', 'medium')
                        top_insights.append(f"- {category}: {description} (Priority: {priority})")
                    else:
                        top_insights.append(f"- {category}: {insight}")
        return "\n".join(top_insights) if top_insights else "No significant insights found"

    def extract_business_impact_for_llm(self, prioritized_insights: Dict[str, Any]) -> str:
        """Extract business impact for LLM context."""
        impacts = []
        business_insights = prioritized_insights.get('business_impact', [])
        if isinstance(business_insights, list):
            for insight in business_insights[:3]:  # Top 3 business impacts
                if isinstance(insight, dict):
                    impact = insight.get('description', str(insight))
                    impacts.append(f"- {impact}")
                else:
                    impacts.append(f"- {insight}")
        return "\n".join(impacts) if impacts else "Business impact analysis not available"

    def extract_data_overview_for_llm(self, analysis_data: Dict[str, Any]) -> str:
        """Extract data overview for LLM context."""
        overview = []
        if 'snow_df' in analysis_data and analysis_data['snow_df'] is not None:
            snow_shape = analysis_data['snow_df'].shape
            overview.append(f"ServiceNow data: {snow_shape[0]} records, {snow_shape[1]} columns")
        if 'dq_df' in analysis_data and analysis_data['dq_df'] is not None:
            dq_shape = analysis_data['dq_df'].shape
            overview.append(f"Data Quality data: {dq_shape[0]} records, {dq_shape[1]} columns")
        
        # Add clustering info if available
        if 'snow_clusters' in analysis_data:
            unique_clusters = len(set(analysis_data['snow_clusters']))
            overview.append(f"Identified {unique_clusters} ServiceNow clusters")
        if 'dq_clusters' in analysis_data:
            unique_clusters = len(set(analysis_data['dq_clusters']))
            overview.append(f"Identified {unique_clusters} Data Quality clusters")
        
        return "; ".join(overview) if overview else "Data overview not available"

    def extract_key_recommendations_for_llm(self, prioritized_insights: Dict[str, Any]) -> str:
        """Extract key recommendations for LLM context."""
        recommendations = []
        rec_insights = prioritized_insights.get('recommendations', [])
        if isinstance(rec_insights, list):
            for rec in rec_insights[:5]:  # Top 5 recommendations
                if isinstance(rec, dict):
                    description = rec.get('description', str(rec))
                    priority = rec.get('priority', 'medium')
                    recommendations.append(f"- {description} (Priority: {priority})")
                else:
                    recommendations.append(f"- {rec}")
        return "\n".join(recommendations) if recommendations else "No specific recommendations available"

    def extract_detailed_insights_for_llm(self, prioritized_insights: Dict[str, Any]) -> str:
        """Extract detailed insights for LLM context."""
        detailed = []
        for category, insights in prioritized_insights.items():
            if isinstance(insights, list) and insights:
                detailed.append(f"\n**{category.replace('_', ' ').title()}:**")
                for insight in insights[:5]:  # Top 5 per category
                    if isinstance(insight, dict):
                        description = insight.get('description', str(insight))
                        detailed.append(f"- {description}")
                    else:
                        detailed.append(f"- {insight}")
        return "\n".join(detailed) if detailed else "No detailed insights available"

    def extract_data_context_for_llm(self, analysis_data: Dict[str, Any]) -> str:
        """Extract data context for LLM context."""
        context = []
        
        # Data quality classification results
        if 'snow_df' in analysis_data and analysis_data['snow_df'] is not None:
            snow_df = analysis_data['snow_df']
            if 'data_quality_related' in snow_df.columns:
                dq_issues = snow_df[snow_df['data_quality_related'] == 'Yes'].shape[0]
                total_issues = snow_df.shape[0]
                context.append(f"ServiceNow: {dq_issues}/{total_issues} issues are data quality related")
        
        if 'dq_df' in analysis_data and analysis_data['dq_df'] is not None:
            dq_df = analysis_data['dq_df']
            if 'data_quality_related' in dq_df.columns:
                dq_issues = dq_df[dq_df['data_quality_related'] == 'Yes'].shape[0]
                total_issues = dq_df.shape[0]
                context.append(f"Data Quality: {dq_issues}/{total_issues} issues are data quality related")
        
        # Cluster information
        if 'snow_themes' in analysis_data:
            context.append(f"ServiceNow clusters: {len(analysis_data['snow_themes'])} thematic groups identified")
        if 'dq_themes' in analysis_data:
            context.append(f"Data Quality clusters: {len(analysis_data['dq_themes'])} thematic groups identified")
        
        return "; ".join(context) if context else "Data context not available"

    def extract_trend_analysis_for_llm(self, prioritized_insights: Dict[str, Any]) -> str:
        """Extract trend analysis for LLM context."""
        trends = []
        temporal_insights = prioritized_insights.get('temporal_trends', [])
        if isinstance(temporal_insights, list):
            for trend in temporal_insights[:3]:  # Top 3 trends
                if isinstance(trend, dict):
                    description = trend.get('description', str(trend))
                    trends.append(f"- {description}")
                else:
                    trends.append(f"- {trend}")
        return "\n".join(trends) if trends else "No significant temporal trends identified"

    def generate_executive_summary(self, prioritized_insights: Dict[str, Any]) -> str:
        """Fallback method for executive summary without LLM."""
        total_insights = sum(len(insights) for insights in prioritized_insights.values() if isinstance(insights, list))
        return f"Analysis completed with {total_insights} insights across {len(prioritized_insights)} categories"

    def create_insight_report(self, prioritized_insights: Dict[str, Any], executive_summary: str) -> str:
        """Fallback method for insight report without LLM."""
        report = f"Executive Summary: {executive_summary}\n\n"
        for category, insights in prioritized_insights.items():
            if isinstance(insights, list) and insights:
                report += f"{category.replace('_', ' ').title()}:\n"
                for insight in insights[:3]:  # Top 3 per category
                    if isinstance(insight, dict):
                        report += f"- {insight.get('description', str(insight))}\n"
                    else:
                        report += f"- {insight}\n"
                report += "\n"
        return report

    def get_top_priority_insights(self, prioritized_insights: Dict[str, Any]) -> List[str]:
        """Get top priority insights for summary."""
        top_insights = []
        for category, insights in prioritized_insights.items():
            if isinstance(insights, list):
                for insight in insights[:2]:  # Top 2 per category
                    if isinstance(insight, dict):
                        top_insights.append(f"{category}: {insight.get('description', str(insight))}")
                    else:
                        top_insights.append(f"{category}: {insight}")
        return top_insights[:10]  # Limit to top 10 overall
