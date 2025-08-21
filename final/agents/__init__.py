"""
Intelligent Agents Package for ML Analysis System

This package contains specialized intelligent agents for different aspects of ML analysis:
- Orchestration Agent: Coordinates and manages the overall analysis workflow
- Quality Assurance Agent: Validates data quality and analysis results
- Adaptive Learning Agent: Learns from analysis patterns and optimizes parameters
- Insight Generation Agent: Generates actionable insights from analysis results
- RAG Agent: Handles retrieval augmented generation for interactive queries
"""

from .orchestration_agent import OrchestrationAgent
from .quality_assurance_agent import QualityAssuranceAgent
from .adaptive_learning_agent import AdaptiveLearningAgent
from .insight_generation_agent import InsightGenerationAgent
from .rag_agent import IntelligentRAGAgent

__all__ = [
    "OrchestrationAgent",
    "QualityAssuranceAgent",
    "AdaptiveLearningAgent",
    "InsightGenerationAgent",
    "IntelligentRAGAgent",
]

__version__ = "1.0.0"
__author__ = "CDAO Intelligent Team"
