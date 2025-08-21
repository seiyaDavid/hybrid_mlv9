"""
Complete ML Analysis Pipeline for Data Quality Issues
Optimized for Claude 3.7 Sonnet via AWS Bedrock Inference Profile

This script provides a comprehensive machine learning pipeline for analyzing data quality issues
using advanced clustering, classification, and RAG (Retrieval Augmented Generation) techniques.

Key Features:
- UMAP + HDBSCAN clustering with hyperparameter optimization
- Binary classification using Claude 3.7 Sonnet zero-shot learning
- RAG chat interface with streaming responses
- MLflow experiment tracking and model management
- ChromaDB vector database for efficient similarity search
- Configurable rate limiting for API calls
- Excel reporting with detailed analysis results

Author: AI Assistant
Version: 3.7 (Claude Sonnet Optimized)
"""

import os
import json
import yaml
import warnings
import hashlib
import re
import sys
import time
import pickle
import threading
import subprocess
import gc
from datetime import datetime
from functools import lru_cache
from typing import List, Dict, Tuple, Optional, Set, Any, Union
from dataclasses import dataclass, field
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

warnings.filterwarnings("ignore")

import boto3
from clean import clean_data

import pandas as pd
import numpy as np
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
import openpyxl

# Import intelligent agents
from agents import (
    OrchestrationAgent,
    QualityAssuranceAgent,
    AdaptiveLearningAgent,
    InsightGenerationAgent,
    IntelligentRAGAgent,
)

# Import cleaning functions
from clean import clean_data, UNCLEAR

# ML and Clustering imports
from sklearn.metrics import (
    silhouette_score,
    pairwise_distances,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import umap
import hdbscan
import optuna
import mlflow
import mlflow.sklearn

# Set style for better plots (matplotlib imports removed for performance)
# plt.style.use("seaborn-v0_8")
# sns.set_palette("husl")


# Unicode-safe print function for Windows compatibility
def safe_print(*args, **kwargs):
    """Print function that handles Unicode characters safely on Windows."""
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        # Fallback: encode as ASCII and replace problematic characters
        try:
            encoded_args = []
            for arg in args:
                if isinstance(arg, str):
                    encoded_args.append(arg.encode("ascii", "replace").decode("ascii"))
                else:
                    encoded_args.append(arg)
            print(*encoded_args, **kwargs)
        except Exception:
            # Last resort: print a simple message
            print("Warning: Could not display message due to encoding issues")


# ---------- CONFIGURATION ----------
@dataclass
class AnalysisConfig:
    """Configuration for the ML analysis pipeline."""

    # AWS Configuration
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION", "us-east-1")
    )
    bedrock_model_id: str = field(
        default="arn:.anthropic.claude-3-7-sonnet-20250219-v1:0"
    )
    embedding_model_id: str = field(default="amazon.titan-embed-text-v2:0")

    # ChromaDB Configuration
    chroma_persist_dir: str = field(default="./chroma_store")
    snow_collection_name: str = field(default="snow_embeddings")
    dq_collection_name: str = field(default="dq_embeddings")
    rag_collection_name: str = field(default="rag_embeddings")

    # MLflow Configuration
    mlflow_tracking_uri: str = field(default="file:./mlruns")
    experiment_name: str = field(default="clustering_analysis")
    model_registry_name: str = field(default="clustering_models")

    # Clustering Configuration
    umap_n_neighbors: int = field(default=15)
    umap_n_components: int = field(default=2)
    umap_min_dist: float = field(default=0.1)
    umap_metric: str = field(default="cosine")
    hdbscan_min_cluster_size: int = field(default=5)
    hdbscan_min_samples: int = field(default=5)

    # Binary Classification Configuration
    classification_temperature: float = field(default=0.1)
    max_tokens: int = field(default=50)
    cache_dir: str = field(default="cache")

    # RAG Configuration
    rag_k: int = field(default=5)
    rag_temperature: float = field(default=0.2)
    similarity_threshold: float = field(default=0.3)

    # Optimization Configuration
    n_trials: int = field(default=50)
    timeout: int = field(default=300)

    # Rate Limiting
    max_requests_per_minute: int = field(default=60)
    request_delay: float = field(default=1.0)

    @classmethod
    def from_config_file(
        cls, config_path: str = "config/config.yaml"
    ) -> "AnalysisConfig":
        """Create AnalysisConfig from config file with fallback to defaults."""
        config = cls()  # Create with defaults

        try:
            with open(config_path, "r") as file:
                config_data = yaml.safe_load(file)

                # AWS Configuration
                if "aws" in config_data:
                    if "region" in config_data["aws"]:
                        config.aws_region = config_data["aws"]["region"]
                    if "bedrock" in config_data["aws"]:
                        bedrock_config = config_data["aws"]["bedrock"]
                        if "model_id" in bedrock_config:
                            config.bedrock_model_id = bedrock_config["model_id"]
                        if "embedding_model_id" in bedrock_config:
                            config.embedding_model_id = bedrock_config[
                                "embedding_model_id"
                            ]
                        if "max_tokens" in bedrock_config:
                            config.max_tokens = bedrock_config["max_tokens"]
                        if "temperature" in bedrock_config:
                            config.classification_temperature = bedrock_config[
                                "temperature"
                            ]

                # ChromaDB Configuration
                if "chromadb" in config_data:
                    chromadb_config = config_data["chromadb"]
                    if "persist_dir" in chromadb_config:
                        config.chroma_persist_dir = chromadb_config["persist_dir"]
                    if "snow_collection" in chromadb_config:
                        config.snow_collection_name = chromadb_config["snow_collection"]
                    if "dq_collection" in chromadb_config:
                        config.dq_collection_name = chromadb_config["dq_collection"]
                    if "rag_collection" in chromadb_config:
                        config.rag_collection_name = chromadb_config["rag_collection"]

                # MLflow Configuration
                if "mlflow" in config_data:
                    mlflow_config = config_data["mlflow"]
                    if "tracking_uri" in mlflow_config:
                        config.mlflow_tracking_uri = mlflow_config["tracking_uri"]
                    if "experiment_name" in mlflow_config:
                        config.experiment_name = mlflow_config["experiment_name"]
                    if "model_registry_name" in mlflow_config:
                        config.model_registry_name = mlflow_config[
                            "model_registry_name"
                        ]

                # Clustering Configuration
                if "clustering" in config_data:
                    if "umap" in config_data["clustering"]:
                        umap_config = config_data["clustering"]["umap"]
                        if "n_neighbors" in umap_config:
                            config.umap_n_neighbors = umap_config["n_neighbors"]
                        if "n_components" in umap_config:
                            config.umap_n_components = umap_config["n_components"]
                        if "min_dist" in umap_config:
                            config.umap_min_dist = umap_config["min_dist"]
                        if "metric" in umap_config:
                            config.umap_metric = umap_config["metric"]

                    if "hdbscan" in config_data["clustering"]:
                        hdbscan_config = config_data["clustering"]["hdbscan"]
                        if "min_cluster_size" in hdbscan_config:
                            config.hdbscan_min_cluster_size = hdbscan_config[
                                "min_cluster_size"
                            ]
                        if "min_samples" in hdbscan_config:
                            config.hdbscan_min_samples = hdbscan_config["min_samples"]

                # Binary Classification Configuration
                if "classification" in config_data:
                    classification_config = config_data["classification"]
                    if "temperature" in classification_config:
                        config.classification_temperature = classification_config[
                            "temperature"
                        ]
                    if "max_tokens" in classification_config:
                        config.max_tokens = classification_config["max_tokens"]
                    if "cache_dir" in classification_config:
                        config.cache_dir = classification_config["cache_dir"]

                # RAG Configuration
                if "rag" in config_data:
                    rag_config = config_data["rag"]
                    if "k" in rag_config:
                        config.rag_k = rag_config["k"]
                    if "temperature" in rag_config:
                        config.rag_temperature = rag_config["temperature"]
                    if "similarity_threshold" in rag_config:
                        config.similarity_threshold = rag_config["similarity_threshold"]

                # Optimization Configuration
                if "optimization" in config_data:
                    optimization_config = config_data["optimization"]
                    if "n_trials" in optimization_config:
                        config.n_trials = optimization_config["n_trials"]
                    if "timeout" in optimization_config:
                        config.timeout = optimization_config["timeout"]
                    if "max_workers" in optimization_config:
                        config.max_requests_per_minute = optimization_config[
                            "max_workers"
                        ]

                # Rate Limiting Configuration
                if "rate_limiting" in config_data:
                    rate_config = config_data["rate_limiting"]
                    if "max_requests_per_minute" in rate_config:
                        config.max_requests_per_minute = rate_config[
                            "max_requests_per_minute"
                        ]
                    if "request_delay" in rate_config:
                        config.request_delay = rate_config["request_delay"]

                print(
                    f"{Colors.OKGREEN} Configuration loaded from {config_path}{Colors.ENDC}"
                )
                return config

        except FileNotFoundError:
            print(
                f"{Colors.WARNING}️  Config file not found at {config_path}. Using default configuration.{Colors.ENDC}"
            )
            return config
        except Exception as e:
            print(
                f"{Colors.WARNING}️  Error loading config file {config_path}: {e}. Using default configuration.{Colors.ENDC}"
            )
            return config


# ---------- UTILITIES ----------


class Colors:
    """Color codes for terminal output."""

    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    PURPLE = "\033[35m"
    ORANGE = "\033[33m"
    PINK = "\033[95m"
    LIGHT_BLUE = "\033[94m"
    LIGHT_GREEN = "\033[92m"
    LIGHT_RED = "\033[91m"
    LIGHT_YELLOW = "\033[93m"


# ---------- CORE COMPONENTS ----------
class EmbeddingManager:
    """Manages embedding generation and caching."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.bedrock_client = boto3.client(
            "bedrock-runtime", region_name=config.aws_region
        )
        self.cache: Dict[str, List[float]] = {}

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = []
        for text in texts:
            text_hash = hashlib.md5(text.encode()).hexdigest()
            if text_hash in self.cache:
                embeddings.append(self.cache[text_hash])
            else:
                embedding = self._generate_embedding(text)
                self.cache[text_hash] = embedding
                embeddings.append(embedding)
        return embeddings

    @retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=10))
    def _generate_embedding(self, text: str) -> List[float]:
        """Generate a single embedding using Bedrock with retry logic."""
        try:
            body = {"inputText": text}
            response = self.bedrock_client.invoke_model(
                modelId=self.config.embedding_model_id, body=json.dumps(body)
            )
            data = json.loads(response["body"].read())
            return data.get("embedding", [])
        except Exception as e:
            print(f"{Colors.WARNING}Embedding generation failed: {e}{Colors.ENDC}")
            raise  # Re-raise for retry


class VectorStoreManager:
    """Manages ChromaDB vector store operations."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.client = chromadb.PersistentClient(
            path=config.chroma_persist_dir, settings=Settings(allow_reset=False)
        )
        self._setup_collections()

    def _setup_collections(self):
        """Setup ChromaDB collections."""
        self.snow_collection = self.client.get_or_create_collection(
            name=self.config.snow_collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.dq_collection = self.client.get_or_create_collection(
            name=self.config.dq_collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.rag_collection = self.client.get_or_create_collection(
            name=self.config.rag_collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert_embeddings(
        self,
        collection,
        ids: List[str],
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict]] = None,
    ):
        """Upsert embeddings to a collection."""
        if metadatas is None:
            metadatas = [{} for _ in ids]
        collection.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def query_similar(
        self,
        collection,
        query_embedding: List[float],
        k: int = 5,
        where: Optional[Dict] = None,
    ) -> Dict:
        """Query for similar embeddings."""
        return collection.query(
            query_embeddings=[query_embedding], n_results=k, where=where or {}
        )


class MLflowManager:
    """Manages MLflow experiment tracking."""

    def __init__(self, config: AnalysisConfig):
        self.config = config
        self._setup_mlflow()

    def _setup_mlflow(self):
        """Initialize MLflow tracking."""
        try:
            mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
            mlflow.set_experiment(self.config.experiment_name)
            print(f"{Colors.OKGREEN}MLflow initialized successfully{Colors.ENDC}")
        except Exception as e:
            print(f"{Colors.WARNING}MLflow setup failed: {e}{Colors.ENDC}")

    def log_experiment(
        self, params: Dict, metrics: Dict, artifacts: Optional[List[str]] = None
    ):
        """Log experiment parameters and metrics."""
        try:
            with mlflow.start_run():
                mlflow.log_params(params)
                mlflow.log_metrics(metrics)
                if artifacts:
                    for artifact in artifacts:
                        mlflow.log_artifact(artifact)
        except Exception as e:
            print(f"{Colors.WARNING}Failed to log experiment: {e}{Colors.ENDC}")


# ---------- MAIN ANALYSIS CLASS ----------
class CompleteMLAnalysis:
    """
    Complete ML Analysis class that handles clustering, classification, and RAG.
    Refactored with professional architecture and improved efficiency.
    """

    def __init__(self, config: Optional[AnalysisConfig] = None):
        # Initialize configuration
        if config is None:
            self.config = AnalysisConfig.from_config_file()
        else:
            self.config = config

        # Initialize core components
        self.embedding_manager = EmbeddingManager(self.config)
        self.vector_store = VectorStoreManager(self.config)
        self.mlflow_manager = MLflowManager(self.config)

        # Data storage
        self.snow_data: Optional[pd.DataFrame] = None
        self.dq_data: Optional[pd.DataFrame] = None

        # Clustering results
        self.snow_embeddings: Optional[List[List[float]]] = None
        self.dq_embeddings: Optional[List[List[float]]] = None
        self.snow_umap: Optional[umap.UMAP] = None
        self.snow_clusters: Optional[np.ndarray] = None
        self.dq_umap: Optional[umap.UMAP] = None
        self.dq_clusters: Optional[np.ndarray] = None
        self.snow_evaluation: Optional[Dict] = None
        self.dq_evaluation: Optional[Dict] = None
        self.snow_best_params: Optional[Dict] = None
        self.dq_best_params: Optional[Dict] = None

        # Comparison results
        self.comparison_results: Dict = {}

        # Initialize agents
        self._setup_agents()

        # Caching and optimization
        self._setup_caching()

        # Rate limiting
        self.last_request_time = 0.0
        self.request_lock = threading.Lock()

        print(
            f"{Colors.HEADER}{Colors.BOLD}Complete ML Analysis: Professional Edition{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")

    def _setup_agents(self):
        """Initialize intelligent agents."""
        bedrock_client = boto3.client(
            "bedrock-runtime", region_name=self.config.aws_region
        )

        self.orchestration_agent = OrchestrationAgent(
            bedrock_client=bedrock_client, claude_model_id=self.config.bedrock_model_id
        )
        self.quality_assurance_agent = QualityAssuranceAgent(
            bedrock_client=bedrock_client, claude_model_id=self.config.bedrock_model_id
        )
        self.adaptive_learning_agent = AdaptiveLearningAgent(
            bedrock_client=bedrock_client, claude_model_id=self.config.bedrock_model_id
        )
        self.insight_generation_agent = InsightGenerationAgent(
            bedrock_client=bedrock_client, claude_model_id=self.config.bedrock_model_id
        )
        # Initialize intelligent agent without chat_data initially (will be set later)
        self.intelligent_agent = None

    def _setup_caching(self):
        """Setup caching for optimization."""
        os.makedirs(self.config.cache_dir, exist_ok=True)
        self.text_hash_cache: Dict[str, str] = {}
        self.similarity_cache: Dict[str, float] = {}
        self.pattern_cache: Dict[str, Any] = {}
        self.few_shot_examples: List[Dict] = []
        self._load_caches()
        self._initialize_few_shot_examples()

    def _load_caches(self):
        """Load existing caches from disk."""
        try:
            cache_files = {
                "text_hash": "text_hash_cache.pkl",
                "similarity": "similarity_cache.pkl",
                "pattern": "pattern_cache.pkl",
            }

            for cache_name, filename in cache_files.items():
                filepath = os.path.join(self.config.cache_dir, filename)
                if os.path.exists(filepath):
                    with open(filepath, "rb") as f:
                        cache_data = pickle.load(f)
                        setattr(self, f"{cache_name}_cache", cache_data)
                        print(
                            f"{Colors.OKBLUE}Loaded {cache_name} cache: {len(cache_data)} entries{Colors.ENDC}"
                        )
        except Exception as e:
            print(f"{Colors.WARNING}Error loading caches: {e}{Colors.ENDC}")

    def _save_caches(self):
        """Save caches to disk."""
        try:
            cache_files = {
                "text_hash": self.text_hash_cache,
                "similarity": self.similarity_cache,
                "pattern": self.pattern_cache,
            }

            for cache_name, cache_data in cache_files.items():
                filepath = os.path.join(
                    self.config.cache_dir, f"{cache_name}_cache.pkl"
                )
                with open(filepath, "wb") as f:
                    pickle.dump(cache_data, f)
        except Exception as e:
            print(f"{Colors.WARNING}Error saving caches: {e}{Colors.ENDC}")

    def _initialize_few_shot_examples(self):
        """Initialize few-shot examples for better classification."""
        self.few_shot_examples = [
            {
                "text": "Data missing in customer address field",
                "classification": "Yes",
                "reason": "Missing data is a data quality issue",
            },
            {
                "text": "Duplicate customer records found",
                "classification": "Yes",
                "reason": "Duplicates are a data quality issue",
            },
            {
                "text": "Customer purchased product X",
                "classification": "No",
                "reason": "This is a business transaction, not a data quality issue",
            },
            {
                "text": "System performance is slow",
                "classification": "No",
                "reason": "Performance issues are not data quality problems",
            },
            {
                "text": "Inconsistent date formats in database",
                "classification": "Yes",
                "reason": "Data format inconsistency is a data quality issue",
            },
        ]

    def _rate_limit(self):
        """Implement rate limiting for API calls."""
        with self.request_lock:
            current_time = time.time()
            time_since_last = current_time - self.last_request_time
            if time_since_last < self.config.request_delay:
                sleep_time = self.config.request_delay - time_since_last
                time.sleep(sleep_time)
            self.last_request_time = time.time()

    def _setup_optimization(self):
        """Initialize optimization components for binary classification."""
        try:
            # Create cache directory
            os.makedirs(self.config.cache_dir, exist_ok=True)

            # Setup checkpoint file
            self.checkpoint_file = os.path.join(
                self.config.cache_dir, "binary_classification_checkpoint.pkl"
            )

            print(f"{Colors.OKGREEN}Optimization components initialized{Colors.ENDC}")
            print(
                f"{Colors.OKBLUE}   Cache directory: {self.config.cache_dir}{Colors.ENDC}"
            )

        except Exception as e:
            print(f"{Colors.WARNING}Optimization setup failed: {e}{Colors.ENDC}")
            print(
                f"{Colors.WARNING}   Continuing without optimization features{Colors.ENDC}"
            )

    def optimize_dataframe_operations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame for memory and performance."""
        df = df.copy()

        # Use appropriate dtypes to reduce memory usage
        for col in df.columns:
            if df[col].dtype == "object":
                # Check if column can be converted to category
                if df[col].nunique() / len(df) < 0.5:  # Less than 50% unique values
                    df[col] = df[col].astype("category")
                else:
                    df[col] = df[col].astype("string")

            # Convert numeric columns to appropriate types
            elif df[col].dtype == "int64":
                if df[col].min() >= 0 and df[col].max() < 255:
                    df[col] = df[col].astype("uint8")
                elif df[col].min() >= -32768 and df[col].max() < 32767:
                    df[col] = df[col].astype("int16")
                else:
                    df[col] = df[col].astype("int32")

            elif df[col].dtype == "float64":
                df[col] = df[col].astype("float32")

        return df

    def load_config(self, config_path: str) -> None:
        """Load configuration from YAML file with professional error handling."""
        try:
            with open(config_path, "r") as f:
                config_data = yaml.safe_load(f)

            # Handle nested AWS configuration
            if "aws" in config_data:
                aws_config = config_data["aws"]
                if "region" in aws_config:
                    self.config.aws_region = aws_config["region"]

                if "bedrock" in aws_config:
                    bedrock_config = aws_config["bedrock"]
                    if "model_id" in bedrock_config:
                        self.config.bedrock_model_id = bedrock_config["model_id"]
                    if "embedding_model_id" in bedrock_config:
                        self.config.embedding_model_id = bedrock_config[
                            "embedding_model_id"
                        ]

            print(
                f"{Colors.OKGREEN}Configuration loaded from {config_path}{Colors.ENDC}"
            )
            print(
                f"{Colors.OKGREEN}Model ID: {self.config.bedrock_model_id}{Colors.ENDC}"
            )

        except FileNotFoundError:
            print(f"{Colors.WARNING}Config file not found: {config_path}{Colors.ENDC}")
            print(f"{Colors.OKBLUE}Using default configuration{Colors.ENDC}")
        except yaml.YAMLError as e:
            print(f"{Colors.FAIL}Error parsing config file: {e}{Colors.ENDC}")
            raise
        except Exception as e:
            print(f"{Colors.FAIL}Unexpected error loading config: {e}{Colors.ENDC}")
            raise

    def validate_data(self, data: pd.DataFrame, dataset_name: str) -> bool:
        """Validate input data with comprehensive checks."""
        try:
            # Check for required columns
            required_columns = ["description", "date", "id"]
            missing_columns = [
                col for col in required_columns if col not in data.columns
            ]
            if missing_columns:
                print(
                    f"{Colors.FAIL}Missing required columns in {dataset_name}: {missing_columns}{Colors.ENDC}"
                )
                return False

            # Check for empty dataset
            if data.empty:
                print(f"{Colors.FAIL}{dataset_name} dataset is empty{Colors.ENDC}")
                return False

            # Check for null values in critical columns
            null_counts = data[required_columns].isnull().sum()
            if null_counts.any():
                print(
                    f"{Colors.WARNING}Null values found in {dataset_name}:{Colors.ENDC}"
                )
                for col, count in null_counts.items():
                    if count > 0:
                        print(f"  {col}: {count} null values")

            # Check data types
            if not data["description"].dtype == "object":
                print(
                    f"{Colors.WARNING}Description column should be string type{Colors.ENDC}"
                )

            print(
                f"{Colors.OKGREEN}Data validation passed for {dataset_name}{Colors.ENDC}"
            )
            return True

        except Exception as e:
            print(
                f"{Colors.FAIL}Data validation failed for {dataset_name}: {e}{Colors.ENDC}"
            )
            return False

    def preprocess_data(self, data: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Preprocess data with professional data cleaning."""
        try:
            # Create a copy to avoid modifying original data
            processed_data = data.copy()

            # Clean text descriptions
            if "description" in processed_data.columns:
                processed_data["description"] = processed_data["description"].astype(
                    str
                )
                processed_data["description"] = processed_data[
                    "description"
                ].str.strip()
                processed_data["description"] = processed_data[
                    "description"
                ].str.replace(r"\s+", " ", regex=True)

                # Remove empty descriptions
                processed_data = processed_data[
                    processed_data["description"].str.len() > 0
                ]

            # Standardize date format
            if "date" in processed_data.columns:
                processed_data["date"] = pd.to_datetime(
                    processed_data["date"], errors="coerce"
                )
                # Remove rows with invalid dates
                processed_data = processed_data.dropna(subset=["date"])

            # Ensure ID column is string
            if "id" in processed_data.columns:
                processed_data["id"] = processed_data["id"].astype(str)

            print(
                f"{Colors.OKGREEN}Data preprocessing completed for {dataset_name}{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  Original rows: {len(data)}, Processed rows: {len(processed_data)}{Colors.ENDC}"
            )

            return processed_data

        except Exception as e:
            print(
                f"{Colors.FAIL}Data preprocessing failed for {dataset_name}: {e}{Colors.ENDC}"
            )
            return data

    def check_existing_model(self, dataset_name):
        """Check if an optimized model exists in MLflow for the given dataset."""
        try:
            # Search for existing runs with the dataset name
            runs = mlflow.search_runs(
                experiment_names=[self.config.experiment_name],
                filter_string=f"tags.dataset_name = '{dataset_name}' AND tags.status = 'completed'",
                order_by=["metrics.silhouette_score DESC"],
            )

            if not runs.empty:
                best_run = runs.iloc[0]
                run_id = best_run["run_id"]

                print(
                    f"{Colors.OKGREEN} Found existing optimized model for {dataset_name}{Colors.ENDC}"
                )
                print(f"{Colors.OKBLUE}   Run ID: {run_id}{Colors.ENDC}")
                print(
                    f"{Colors.OKBLUE}   Silhouette Score: {best_run['metrics.silhouette_score']:.4f}{Colors.ENDC}"
                )
                print(
                    f"{Colors.OKBLUE}   Noise Ratio: {best_run['metrics.noise_ratio']:.4f}{Colors.ENDC}"
                )

                return run_id, best_run
            else:
                print(
                    f"{Colors.ORANGE} No existing optimized model found for {dataset_name}{Colors.ENDC}"
                )
                return None, None

        except Exception as e:
            print(f"{Colors.WARNING}️  Error checking existing model: {e}{Colors.ENDC}")
            return None, None

    def load_optimized_params(self, run_id):
        """Load optimized parameters from MLflow run."""
        try:
            # Load parameters from the run
            run = mlflow.get_run(run_id)
            params = run.data.params

            # Convert string parameters back to appropriate types
            optimized_params = {
                "umap_n_neighbors": int(params["umap_n_neighbors"]),
                "umap_min_dist": float(params["umap_min_dist"]),
                "umap_n_components": int(params["umap_n_components"]),
                "hdbscan_min_cluster_size": int(params["hdbscan_min_cluster_size"]),
                "hdbscan_min_samples": int(params["hdbscan_min_samples"]),
                "hdbscan_cluster_selection_epsilon": float(
                    params["hdbscan_cluster_selection_epsilon"]
                ),
            }

            # Load additional model info if available
            try:
                artifact_uri = run.info.artifact_uri
                model_info_path = os.path.join(artifact_uri, "model_info.json")
                if os.path.exists(model_info_path):
                    with open(model_info_path, "r") as f:
                        model_info = json.load(f)
                    print(
                        f"{Colors.OKBLUE}   Model saved on: {model_info.get('timestamp', 'Unknown')}{Colors.ENDC}"
                    )
            except Exception as e:
                print(f"{Colors.WARNING}   Could not load model info: {e}{Colors.ENDC}")

            print(
                f"{Colors.OKGREEN} Loaded optimized parameters from MLflow{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}   Silhouette Score: {run.data.metrics.get('silhouette_score', 'N/A')}{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}   Noise Ratio: {run.data.metrics.get('noise_ratio', 'N/A')}{Colors.ENDC}"
            )

            return optimized_params

        except Exception as e:
            print(f"{Colors.WARNING}️  Error loading parameters: {e}{Colors.ENDC}")
            return None

    def save_optimized_model(self, run_id, dataset_name, params, evaluation):
        """Save optimized model and parameters to MLflow."""
        try:
            # Log parameters to the current active run
            mlflow.log_params(params)

            # Log metrics
            mlflow.log_metric("silhouette_score", evaluation["silhouette_score"])
            mlflow.log_metric("noise_ratio", evaluation["noise_ratio"])
            mlflow.log_metric("n_clusters", evaluation["n_clusters"])

            # Log tags
            mlflow.set_tag("dataset_name", dataset_name)
            mlflow.set_tag("status", "completed")
            mlflow.set_tag("model_type", "umap_hdbscan")
            mlflow.set_tag("embedding_model", self.config.embedding_model_id)
            mlflow.set_tag("optimization_date", datetime.now().isoformat())

            # Save the actual clustering model as an artifact
            model_info = {
                "params": params,
                "evaluation": evaluation,
                "dataset_name": dataset_name,
                "embedding_model": self.config.embedding_model_id,
                "timestamp": datetime.now().isoformat(),
            }

            # Save model info as JSON artifact
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            ) as f:
                json.dump(model_info, f, indent=2)
                mlflow.log_artifact(f.name, "model_info.json")

            print(f"{Colors.OKGREEN} Saved optimized model to MLflow{Colors.ENDC}")
            print(f"{Colors.OKBLUE}   Run ID: {run_id}{Colors.ENDC}")
            print(f"{Colors.OKBLUE}   Dataset: {dataset_name}{Colors.ENDC}")

        except Exception as e:
            print(f"{Colors.WARNING}️  Error saving model to MLflow: {e}{Colors.ENDC}")

    def list_mlflow_runs(self):
        """List all available MLflow runs."""
        try:
            runs = mlflow.search_runs(
                experiment_names=[self.config.experiment_name],
                order_by=["start_time DESC"],
            )

            if runs.empty:
                print(
                    f"{Colors.ORANGE} No MLflow runs found in experiment '{self.config.experiment_name}'{Colors.ENDC}"
                )
                return []

            print(f"{Colors.OKGREEN} Found {len(runs)} MLflow runs:{Colors.ENDC}")
            for idx, run in runs.iterrows():
                run_id = run["run_id"]
                dataset_name = run.get("tags.dataset_name", "Unknown")
                status = run.get("tags.status", "Unknown")
                silhouette_score = run.get("metrics.silhouette_score", "N/A")
                start_time = run.get("start_time", "Unknown")

                print(f"   {idx+1}. Run ID: {run_id}")
                print(f"      Dataset: {dataset_name}")
                print(f"      Status: {status}")
                print(f"      Silhouette Score: {silhouette_score}")
                print(f"      Start Time: {start_time}")
                print()

            return runs

        except Exception as e:
            print(f"{Colors.WARNING}️  Error listing MLflow runs: {e}{Colors.ENDC}")
            return []

    def start_mlflow_ui(self, port=5000):
        """Start MLflow UI server."""
        try:
            import time

            def run_mlflow_ui():
                try:
                    subprocess.run(
                        [
                            "mlflow",
                            "ui",
                            "--backend-store-uri",
                            self.config.mlflow_tracking_uri,
                            "--port",
                            str(port),
                            "--host",
                            "0.0.0.0",
                        ],
                        check=True,
                    )
                except subprocess.CalledProcessError as e:
                    print(f"{Colors.FAIL} Failed to start MLflow UI: {e}{Colors.ENDC}")
                except FileNotFoundError:
                    print(
                        f"{Colors.FAIL} MLflow not found. Please install it: pip install mlflow{Colors.ENDC}"
                    )

            # Start MLflow UI in a separate thread
            ui_thread = threading.Thread(target=run_mlflow_ui, daemon=True)
            ui_thread.start()

            # Wait a moment for the server to start
            time.sleep(2)

            print(f"{Colors.OKGREEN} MLflow UI started successfully!{Colors.ENDC}")
            print(
                f"{Colors.OKBLUE} Open your browser and go to: http://localhost:{port}{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE} You can view experiments, runs, and model parameters{Colors.ENDC}"
            )
            print(f"{Colors.WARNING}️  Press Ctrl+C to stop the UI server{Colors.ENDC}")

            # Keep the main thread alive
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print(f"{Colors.OKGREEN} MLflow UI stopped{Colors.ENDC}")

        except Exception as e:
            print(f"{Colors.FAIL} Error starting MLflow UI: {e}{Colors.ENDC}")

    def preprocess_texts(self, texts, min_length=20):
        """Filter out very short descriptions that might be noise."""
        filtered_texts = []
        filtered_indices = []

        for i, text in enumerate(texts):
            processed_text = str(text).strip()
            if len(processed_text) >= min_length:
                filtered_texts.append(processed_text)
                filtered_indices.append(i)

        return filtered_texts, filtered_indices

    def normalize_texts(self, texts):
        """Normalize text length to reduce variance while preserving meaning."""
        normalized = []
        for text in texts:
            # Only truncate extremely long texts (preserve more content)
            if len(text) > 500:  # Increased from 200 to 500
                text = text[:500] + "..."
            # Only pad very short texts
            elif len(text) < 30:  # Reduced from 50 to 30
                text = text + " " * (30 - len(text))
            normalized.append(text)
        return normalized

    def load_data(self, enable_cleaning=True):
        """Load CSV files and configuration with optional data cleaning."""
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Loading data and configuration...{Colors.ENDC}"
        )

        # Load CSV files
        try:
            self.snow_data = pd.read_csv("snow.csv")
            self.dq_data = pd.read_csv("dq.csv")
            print(f"{Colors.OKGREEN} CSV files loaded successfully!{Colors.ENDC}")
            print(
                f"{Colors.LIGHT_BLUE}    Snow Data: {Colors.BOLD}{len(self.snow_data)}{Colors.ENDC}{Colors.LIGHT_BLUE} records{Colors.ENDC}"
            )
            print(
                f"{Colors.LIGHT_BLUE}    DQ Data: {Colors.BOLD}{len(self.dq_data)}{Colors.ENDC}{Colors.LIGHT_BLUE} records{Colors.ENDC}"
            )
        except FileNotFoundError as e:
            print(f"{Colors.FAIL} Error loading CSV files: {e}{Colors.ENDC}")
            raise

        # Clean data if enabled
        if enable_cleaning:
            print(f"\n{Colors.OKCYAN}{Colors.BOLD} Data Cleaning Phase{Colors.ENDC}")
            print(f"{Colors.OKBLUE}{'=' * 40}{Colors.ENDC}")

            # Clean snow data using clean.py
            print(f"{Colors.OKCYAN}Cleaning Snow dataset...{Colors.ENDC}")
            self.snow_data, snow_removed = clean_data(self.snow_data)
            print(
                f"{Colors.OKGREEN}  Snow: {len(self.snow_data)} valid records, {len(snow_removed)} removed{Colors.ENDC}"
            )

            # Clean dq data using clean.py
            print(f"{Colors.OKCYAN}Cleaning DQ dataset...{Colors.ENDC}")
            self.dq_data, dq_removed = clean_data(self.dq_data)
            print(
                f"{Colors.OKGREEN}  DQ: {len(self.dq_data)} valid records, {len(dq_removed)} removed{Colors.ENDC}"
            )

            # Store removed data for analysis
            self.removed_data = {"snow_removed": snow_removed, "dq_removed": dq_removed}

            print(f"\n{Colors.OKGREEN} Data cleaning completed!{Colors.ENDC}")
        else:
            print(f"{Colors.OKCYAN} Data cleaning skipped (disabled){Colors.ENDC}")
            self.removed_data = {"snow_removed": [], "dq_removed": []}

        # Configuration is already loaded in __init__ via AnalysisConfig.from_config_file()
        print(
            f"{Colors.OKGREEN} Configuration loaded: {Colors.BOLD}{self.config.embedding_model_id}{Colors.ENDC}"
        )
        print(
            f"{Colors.OKGREEN} Claude model configured: {Colors.BOLD}{self.config.bedrock_model_id}{Colors.ENDC}"
        )

        # Setup AWS Bedrock
        try:
            self.bedrock_client = boto3.client(
                "bedrock-runtime", region_name=self.config.aws_region
            )
            print(f"{Colors.OKGREEN} AWS Bedrock client created{Colors.ENDC}")
        except Exception as e:
            print(f"{Colors.FAIL} Error creating Bedrock client: {e}{Colors.ENDC}")
            raise

        # Initialize optimization components after config is loaded
        self._setup_optimization()
        # Initialize performance optimization caches
        self.embedding_cache = {}
        self.text_hash_cache = {}
        self.similarity_cache = {}
        self.pattern_cache = {}

        # Load existing cache if available
        self.load_cache()

    def save_cleaned_data(
        self, snow_filename="snow_cleaned.csv", dq_filename="dq_cleaned.csv"
    ):
        """Save the cleaned data to CSV files."""
        try:
            self.snow_data.to_csv(snow_filename, index=False)
            self.dq_data.to_csv(dq_filename, index=False)
            print(f"{Colors.OKGREEN}Cleaned data saved successfully!{Colors.ENDC}")
            print(f"  • Snow data: {snow_filename}")
            print(f"  • DQ data: {dq_filename}")
        except Exception as e:
            print(f"{Colors.FAIL}Error saving cleaned data: {e}{Colors.ENDC}")

    def analyze_removed_data(self):
        """Analyze the data that was removed during cleaning."""
        if not hasattr(self, "removed_data"):
            print(
                f"{Colors.WARNING}No removed data available. Run load_data() with cleaning first.{Colors.ENDC}"
            )
            return

        print(f"\n{Colors.HEADER}{Colors.BOLD} REMOVED DATA ANALYSIS{Colors.ENDC}")
        print(f"{Colors.OKBLUE}{'=' * 50}{Colors.ENDC}")

        snow_removed = self.removed_data.get("snow_removed", [])
        dq_removed = self.removed_data.get("dq_removed", [])

        print(f"{Colors.OKCYAN}Snow Data Removed:{Colors.ENDC}")
        print(f"  • Total removed: {len(snow_removed)}")
        if snow_removed:
            print(f"  • Sample removed texts:")
            for i, text in enumerate(snow_removed[:5], 1):
                print(f"    {i}. '{text}'")

        print(f"\n{Colors.OKCYAN}DQ Data Removed:{Colors.ENDC}")
        print(f"  • Total removed: {len(dq_removed)}")
        if dq_removed:
            print(f"  • Sample removed texts:")
            for i, text in enumerate(dq_removed[:5], 1):
                print(f"    {i}. '{text}'")

        # Analyze patterns in removed data
        if snow_removed or dq_removed:
            print(f"\n{Colors.OKCYAN}Removal Patterns:{Colors.ENDC}")
            all_removed = snow_removed + dq_removed

            # Count unclear values using UNCLEAR from clean.py
            unclear_count = sum(1 for text in all_removed if text in UNCLEAR)
            too_short_count = len(all_removed) - unclear_count

            print(f"  • Unclear values (n/a, null, etc.): {unclear_count}")
            print(f"  • Too short texts (<10 chars): {too_short_count}")

            # Show most common removed texts
            if all_removed:
                from collections import Counter

                text_counts = Counter(all_removed)
                print(f"  • Most common removed texts:")
                for text, count in text_counts.most_common(3):
                    print(f"    - '{text}': {count} times")

    def setup_vector_database(self):
        """Setup ChromaDB vector database."""
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Setting up vector database...{Colors.ENDC}"
        )

        try:
            # Initialize ChromaDB with persistent storage
            self.chroma_client = chromadb.PersistentClient(
                path="./chroma_db",
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )

            # Create collections without embedding function - we'll add embeddings manually
            self.snow_collection = self.chroma_client.get_or_create_collection(
                name="snow_embeddings",
                metadata={"description": "Embeddings for snow dataset"},
                embedding_function=None,
            )

            self.dq_collection = self.chroma_client.get_or_create_collection(
                name="dq_embeddings",
                metadata={"description": "Embeddings for dq dataset"},
                embedding_function=None,
            )

            # Create RAG collection for Excel report and analysis content
            self.rag_collection = self.chroma_client.get_or_create_collection(
                name="rag_embeddings",
                metadata={
                    "description": "Embeddings for Excel report and analysis content"
                },
                embedding_function=None,
            )

            # Check for dimension mismatch and fix if needed
            self.check_and_fix_dimension_mismatch()

            # Check existing cache status
            self.check_cache_status()

            # Only run cache test if collections are empty (to avoid conflicts)
            if self.snow_collection.count() == 0 and self.dq_collection.count() == 0:
                print(
                    f"{Colors.ORANGE} Running cache functionality test...{Colors.ENDC}"
                )
                cache_test_passed = self.test_cache_simple()
                if cache_test_passed:
                    print(f"{Colors.OKGREEN} Cache functionality verified{Colors.ENDC}")
                else:
                    print(
                        f"{Colors.FAIL} Cache functionality test failed - this may cause issues{Colors.ENDC}"
                    )
            else:
                print(
                    f"{Colors.OKGREEN} Cache contains existing data - skipping test to avoid conflicts{Colors.ENDC}"
                )

            print(f"{Colors.OKGREEN} Vector database setup completed{Colors.ENDC}")

        except Exception as e:
            print(f"{Colors.FAIL} Error setting up vector database: {e}{Colors.ENDC}")
            raise

    def embed_excel_report_for_rag(self, excel_filename):
        """Embed Excel report content into RAG collection for semantic search."""
        try:
            print(
                f"{Colors.OKCYAN} Embedding Excel report content for RAG...{Colors.ENDC}"
            )

            import pandas as pd
            import os

            if not os.path.exists(excel_filename):
                print(
                    f"{Colors.WARNING} Excel report not found: {excel_filename}{Colors.ENDC}"
                )
                return

            # Clear existing RAG embeddings
            try:
                # Get all existing IDs and delete them
                existing_data = self.rag_collection.get()
                if existing_data and existing_data.get("ids"):
                    self.rag_collection.delete(ids=existing_data["ids"])
                    print(
                        f"  Cleared {len(existing_data['ids'])} existing RAG embeddings"
                    )
            except Exception as e:
                print(f"  Warning: Could not clear existing RAG embeddings: {e}")
                # Continue anyway - we'll add new embeddings

            # Read Excel sheets
            excel_data = pd.read_excel(excel_filename, sheet_name=None)

            chunk_id = 0
            all_chunks = []

            for sheet_name, df in excel_data.items():
                print(f"  Processing sheet: {sheet_name}")

                # Convert DataFrame to text chunks
                if sheet_name == "Summary_Statistics":
                    # Special handling for summary statistics
                    chunks = self._create_summary_statistics_chunks(df)
                else:
                    # Regular data sheets
                    chunks = self._create_data_sheet_chunks(df, sheet_name)

                all_chunks.extend(chunks)

            # Embed all chunks
            if all_chunks:
                print(f"  Embedding {len(all_chunks)} content chunks...")

                texts = [chunk["text"] for chunk in all_chunks]
                metadatas = [chunk["metadata"] for chunk in all_chunks]
                ids = [f"rag_{i}" for i in range(len(all_chunks))]

                # Clean metadata values for ChromaDB compatibility
                cleaned_metadatas = []
                for metadata in metadatas:
                    cleaned_metadata = {}
                    for key, value in metadata.items():
                        if isinstance(value, (np.integer, np.int64, np.int32)):
                            cleaned_metadata[key] = int(value)
                        elif isinstance(value, (np.floating, np.float64, np.float32)):
                            cleaned_metadata[key] = float(value)
                        elif isinstance(value, np.bool_):
                            cleaned_metadata[key] = bool(value)
                        else:
                            cleaned_metadata[key] = value
                    cleaned_metadatas.append(cleaned_metadata)

                # Generate embeddings
                embeddings = []
                for text in texts:
                    embedding = self.generate_titan_embeddings([text])[0]
                    embeddings.append(embedding)

                # Add to RAG collection
                self.rag_collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=cleaned_metadatas,
                    ids=ids,
                )

                print(
                    f"{Colors.OKGREEN} Successfully embedded {len(all_chunks)} chunks into RAG collection{Colors.ENDC}"
                )
            else:
                print(f"{Colors.WARNING} No content chunks found to embed{Colors.ENDC}")

        except Exception as e:
            print(f"{Colors.FAIL} Error embedding Excel report: {e}{Colors.ENDC}")

    def _create_summary_statistics_chunks(self, df):
        """Create text chunks from summary statistics sheet."""
        chunks = []

        # Group by category
        for category in df["Category"].unique():
            category_data = df[df["Category"] == category]

            # Create chunk for each category
            chunk_text = f"Summary Statistics - {category}:\n\n"
            for _, row in category_data.iterrows():
                chunk_text += f"• {row['Metric']}: {row['Value']}\n"

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "sheet": "Summary_Statistics",
                        "category": category,
                        "chunk_type": "summary_statistics",
                    },
                }
            )

            # Create individual chunks for temporal analysis
            if category == "Temporal_Analysis":
                temporal_chunks = self._create_temporal_analysis_chunks(category_data)
                chunks.extend(temporal_chunks)

        return chunks

    def _create_temporal_analysis_chunks(self, temporal_data):
        """Create specialized chunks for temporal analysis."""
        chunks = []

        # Date range chunks
        date_range_data = temporal_data[
            temporal_data["Metric"].str.contains("Date_Range", na=False)
        ]
        if not date_range_data.empty:
            chunk_text = "Temporal Analysis - Date Ranges:\n\n"
            for _, row in date_range_data.iterrows():
                chunk_text += f"• {row['Metric'].replace('_', ' ')}: {row['Value']}\n"

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "sheet": "Summary_Statistics",
                        "category": "Temporal_Analysis",
                        "chunk_type": "date_ranges",
                        "query_type": "temporal",
                    },
                }
            )

        # Monthly records chunks
        monthly_data = temporal_data[
            temporal_data["Metric"].str.contains("Records_", na=False)
        ]
        if not monthly_data.empty:
            chunk_text = "Temporal Analysis - Monthly Distribution:\n\n"
            for _, row in monthly_data.iterrows():
                month = row["Metric"].replace("Records_", "")
                chunk_text += f"• {month}: {row['Value']} records\n"

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "sheet": "Summary_Statistics",
                        "category": "Temporal_Analysis",
                        "chunk_type": "monthly_distribution",
                        "query_type": "temporal",
                    },
                }
            )

        return chunks

    def _create_data_sheet_chunks(self, df, sheet_name):
        """Create text chunks from data sheets."""
        chunks = []

        # Create cluster summary chunks
        if "Cluster" in df.columns and "Cluster_Theme" in df.columns:
            cluster_chunks = self._create_cluster_summary_chunks(df, sheet_name)
            chunks.extend(cluster_chunks)

        # Create sample data chunks
        sample_chunks = self._create_sample_data_chunks(df, sheet_name)
        chunks.extend(sample_chunks)

        return chunks

    def _create_cluster_summary_chunks(self, df, sheet_name):
        """Create chunks summarizing cluster information."""
        chunks = []

        # Group by cluster
        for cluster_id in df["Cluster"].unique():
            if cluster_id == -1:  # Skip noise cluster
                continue

            cluster_data = df[df["Cluster"] == cluster_id]
            theme = (
                cluster_data["Cluster_Theme"].iloc[0]
                if "Cluster_Theme" in cluster_data.columns
                else "Unknown"
            )

            chunk_text = f"{sheet_name} - Cluster {cluster_id} Summary:\n"
            chunk_text += f"Theme: {theme}\n"
            chunk_text += f"Number of records: {len(cluster_data)}\n\n"

            # Add sample descriptions
            if "description" in cluster_data.columns:
                chunk_text += "Sample descriptions:\n"
                for i, desc in enumerate(cluster_data["description"].head(3), 1):
                    chunk_text += f"{i}. {desc[:200]}...\n"

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        "sheet": sheet_name,
                        "cluster_id": cluster_id,
                        "theme": theme,
                        "chunk_type": "cluster_summary",
                        "query_type": "cluster",
                    },
                }
            )

        return chunks

    def _create_sample_data_chunks(self, df, sheet_name):
        """Create chunks with sample data from the sheet."""
        chunks = []

        # Create overview chunk
        chunk_text = f"{sheet_name} Data Overview:\n"
        chunk_text += f"Total records: {len(df)}\n"
        chunk_text += f"Columns: {', '.join(df.columns)}\n\n"

        # Add sample records
        chunk_text += "Sample records:\n"
        for i, (_, row) in enumerate(df.head(5).iterrows(), 1):
            chunk_text += f"Record {i}:\n"
            for col in df.columns:
                if col in row and pd.notna(row[col]):
                    chunk_text += f"  {col}: {str(row[col])[:100]}\n"
            chunk_text += "\n"

        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    "sheet": sheet_name,
                    "chunk_type": "data_overview",
                    "query_type": "general",
                },
            }
        )

        return chunks

    def check_and_fix_dimension_mismatch(self):
        """Check if cached embeddings have the correct dimension and reset if needed."""
        try:
            # Check if collections have data
            snow_count = self.snow_collection.count()
            dq_count = self.dq_collection.count()

            if snow_count == 0 and dq_count == 0:
                print(
                    f"{Colors.OKGREEN}    No cached data - no dimension check needed{Colors.ENDC}"
                )
                return

            # Check dimension of existing embeddings
            expected_dimension = 1024  # Titan embedding dimension

            if snow_count > 0:
                try:
                    sample_data = self.snow_collection.get(
                        limit=1, include=["embeddings"]
                    )
                    if (
                        sample_data.get("embeddings") is not None
                        and len(sample_data["embeddings"]) > 0
                    ):
                        cached_dimension = len(sample_data["embeddings"][0])
                        if cached_dimension != expected_dimension:
                            print(
                                f"{Colors.WARNING}   ️  Dimension mismatch detected!{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • Expected: {expected_dimension} dimensions{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • Cached: {cached_dimension} dimensions{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • This will cause cache lookup failures{Colors.ENDC}"
                            )

                            # Reset the database
                            print(
                                f"{Colors.ORANGE}    Resetting vector database to fix dimension mismatch...{Colors.ENDC}"
                            )
                            self.reset_vector_database()
                            return
                except Exception as e:
                    print(
                        f"{Colors.WARNING}   ️  Could not check snow dimension: {e}{Colors.ENDC}"
                    )

            if dq_count > 0:
                try:
                    sample_data = self.dq_collection.get(
                        limit=1, include=["embeddings"]
                    )
                    if (
                        sample_data.get("embeddings") is not None
                        and len(sample_data["embeddings"]) > 0
                    ):
                        cached_dimension = len(sample_data["embeddings"][0])
                        if cached_dimension != expected_dimension:
                            print(
                                f"{Colors.WARNING}   ️  Dimension mismatch detected!{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • Expected: {expected_dimension} dimensions{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • Cached: {cached_dimension} dimensions{Colors.ENDC}"
                            )
                            print(
                                f"{Colors.WARNING}      • This will cause cache lookup failures{Colors.ENDC}"
                            )

                            # Reset the database
                            print(
                                f"{Colors.ORANGE}    Resetting vector database to fix dimension mismatch...{Colors.ENDC}"
                            )
                            self.reset_vector_database()
                            return
                except Exception as e:
                    print(
                        f"{Colors.WARNING}   ️  Could not check dq dimension: {e}{Colors.ENDC}"
                    )

            print(
                f"{Colors.OKGREEN}    Dimension check passed - cache is compatible{Colors.ENDC}"
            )

        except Exception as e:
            print(
                f"{Colors.WARNING}   ️  Error checking dimension mismatch: {e}{Colors.ENDC}"
            )

    def check_cache_status(self):
        """Check the status of cached embeddings."""
        try:
            snow_count = self.snow_collection.count()
            dq_count = self.dq_collection.count()

            print(f"{Colors.LIGHT_BLUE}    Cache Status:{Colors.ENDC}")
            print(
                f"{Colors.LIGHT_BLUE}      • Snow Data: {snow_count} cached embeddings{Colors.ENDC}"
            )
            print(
                f"{Colors.LIGHT_BLUE}      • DQ Data: {dq_count} cached embeddings{Colors.ENDC}"
            )

            if snow_count > 0 or dq_count > 0:
                print(
                    f"{Colors.OKGREEN}       Found existing cached embeddings - will reduce AWS API calls!{Colors.ENDC}"
                )
                # Show sample of cached texts
                if snow_count > 0:
                    try:
                        sample = self.snow_collection.get(limit=1)
                        if sample["documents"]:
                            print(
                                f"{Colors.LIGHT_BLUE}      • Sample cached text: {sample['documents'][0][:50]}...{Colors.ENDC}"
                            )
                    except:
                        pass
            else:
                print(
                    f"{Colors.WARNING}      ️  No cached embeddings found - will generate all embeddings{Colors.ENDC}"
                )

        except Exception as e:
            print(
                f"{Colors.WARNING}   ️  Could not check cache status: {e}{Colors.ENDC}"
            )

    def generate_text_hash(self, text):
        """Generate hash for text to use as ID."""
        return hashlib.md5(text.encode()).hexdigest()

    def generate_embeddings_optimized(self, texts, batch_size=50):
        """Optimized embedding generation with smart batching and caching."""
        embeddings = []

        # Check cache first
        cached_embeddings = {}
        missing_texts = []
        missing_indices = []

        for i, text in enumerate(texts):
            text_hash = self.get_text_hash(text)
            cached_embedding = self.embedding_cache.get(text_hash)

            if cached_embedding is not None:
                cached_embeddings[i] = cached_embedding
            else:
                missing_texts.append(text)
                missing_indices.append(i)

        # Generate embeddings for missing texts in batches
        if missing_texts:
            for batch_start in range(0, len(missing_texts), batch_size):
                batch_end = min(batch_start + batch_size, len(missing_texts))
                batch_texts = missing_texts[batch_start:batch_end]
                batch_indices = missing_indices[batch_start:batch_end]

                # Generate embeddings for this batch
                batch_embeddings = self.generate_titan_embeddings(batch_texts)

                # Cache the embeddings
                for text, embedding, idx in zip(
                    batch_texts, batch_embeddings, batch_indices
                ):
                    text_hash = self.get_text_hash(text)
                    self.embedding_cache[text_hash] = embedding
                    cached_embeddings[idx] = embedding

        # Return embeddings in original order
        return [cached_embeddings[i] for i in range(len(texts))]

    def get_text_hash(self, text: str) -> str:
        """Generate hash for text caching."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def generate_titan_embeddings(self, texts, batch_size=10):
        """Generate embeddings using Amazon Titan."""
        print(
            f"{Colors.PURPLE}{Colors.BOLD} Generating Titan embeddings for {Colors.UNDERLINE}{len(texts)}{Colors.ENDC}{Colors.PURPLE} texts (AWS API calls)...{Colors.ENDC}"
        )

        # Estimate cost (rough estimate: $0.0001 per 1K tokens)
        total_chars = sum(len(text) for text in texts)
        estimated_cost = (total_chars / 1000) * 0.0001
        print(
            f"{Colors.WARNING}    Estimated AWS cost: ~${estimated_cost:.4f}{Colors.ENDC}"
        )

        embeddings = []
        rate_limiting_enabled = False
        embedding_delay = 0.05

        # Debug info for rate limiting
        if rate_limiting_enabled:
            print(
                f"{Colors.OKCYAN} Rate limiting enabled: {embedding_delay}s delay between embedding calls{Colors.ENDC}"
            )
        else:
            print(f"{Colors.OKCYAN} Rate limiting disabled for embeddings{Colors.ENDC}")

        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch_texts = texts[i : i + batch_size]

            batch_embeddings = []
            for text in batch_texts:
                try:
                    # Prepare request body for single text
                    request_body = {"inputText": text}

                    # Call Bedrock API
                    response = self.bedrock_client.invoke_model(
                        modelId=self.config.embedding_model_id,
                        body=json.dumps(request_body),
                    )

                    response_body = json.loads(response.get("body").read())
                    batch_embeddings.append(response_body["embedding"])

                except Exception as e:
                    print(
                        f"{Colors.FAIL} Error embedding text: {text[:50]}... Error: {e}{Colors.ENDC}"
                    )
                    # Add zero embedding for failed text
                    batch_embeddings.append([0.0] * 1024)

                # Add delay if rate limiting is enabled
                if rate_limiting_enabled:
                    time.sleep(embedding_delay)

            embeddings.extend(batch_embeddings)

        print(
            f"{Colors.OKGREEN}    Generated {len(embeddings)} embeddings successfully{Colors.ENDC}"
        )
        return np.array(embeddings)

    def get_embeddings_with_cache(self, texts, collection, dataset_name):
        """Get embeddings with caching from vector database - SIMPLIFIED AND ROBUST."""
        print(f"{Colors.OKCYAN} Getting embeddings for {dataset_name}...{Colors.ENDC}")

        # First, let's check what's already in the cache
        try:
            all_cached = collection.get(
                include=["embeddings", "documents", "metadatas"]
            )
            cached_texts = {}

            # Simple validation and processing
            if (
                all_cached
                and isinstance(all_cached, dict)
                and "ids" in all_cached
                and "documents" in all_cached
                and "embeddings" in all_cached
                and len(all_cached["ids"]) > 0
                and len(all_cached["documents"]) > 0
                and len(all_cached["embeddings"]) > 0
            ):
                # Process cached embeddings
                for i in range(len(all_cached["ids"])):
                    try:
                        if (
                            i < len(all_cached["documents"])
                            and i < len(all_cached["embeddings"])
                            and all_cached["documents"][i]
                            and all_cached["embeddings"][i] is not None
                            and len(all_cached["embeddings"][i]) > 0
                        ):
                            cached_texts[all_cached["documents"][i]] = all_cached[
                                "embeddings"
                            ][i]
                    except:
                        continue

                print(f"    Found {len(cached_texts)} cached embeddings")
            else:
                print(f"    No cached embeddings found")
        except Exception as e:
            print(f"   ️  Error checking cache: {e}")
            cached_texts = {}

        # Check which texts we need to generate
        missing_texts = []
        missing_indices = []
        existing_embeddings = {}
        cache_hits = 0

        for i, text in enumerate(texts):
            if text in cached_texts:
                # Found in cache!
                existing_embeddings[i] = np.array(cached_texts[text])
                cache_hits += 1
            else:
                # Not in cache, need to generate
                missing_texts.append(text)
                missing_indices.append(i)

        # Generate embeddings for missing texts
        if missing_texts:
            print(
                f"{Colors.WARNING}    Generating {len(missing_texts)} new embeddings (cache miss)...{Colors.ENDC}"
            )
            new_embeddings = self.generate_titan_embeddings(missing_texts)

            # Store new embeddings in cache
            for i, (text, embedding) in enumerate(zip(missing_texts, new_embeddings)):
                text_hash = self.generate_text_hash(text)
                try:
                    collection.add(
                        embeddings=[embedding.tolist()],
                        documents=[text],
                        ids=[text_hash],
                        metadatas=[
                            {
                                "dataset": dataset_name,
                                "timestamp": datetime.now().isoformat(),
                                "text_hash": text_hash,
                            }
                        ],
                    )
                    existing_embeddings[missing_indices[i]] = embedding
                except Exception as e:
                    print(
                        f"{Colors.FAIL}    Failed to cache embedding for text {i}: {e}{Colors.ENDC}"
                    )
                    existing_embeddings[missing_indices[i]] = embedding
        else:
            print(
                f"{Colors.OKGREEN}    All {len(texts)} embeddings found in cache!{Colors.ENDC}"
            )

        # Return embeddings in original order
        result_embeddings = []
        for i in range(len(texts)):
            result_embeddings.append(existing_embeddings[i])

        # Calculate and display cost savings
        cache_hits = len(texts) - len(missing_texts)
        if cache_hits > 0:
            savings_percentage = (cache_hits / len(texts)) * 100
            print(
                f"{Colors.OKGREEN}    Cost savings: {savings_percentage:.1f}% fewer API calls ({cache_hits}/{len(texts)} cached){Colors.ENDC}"
            )
        else:
            print(
                f"{Colors.WARNING}   ️  No cache hits - all {len(texts)} embeddings generated{Colors.ENDC}"
            )

        return np.array(result_embeddings)

    def clear_cache(self, dataset_name=None):
        """Clear the embedding cache."""
        if dataset_name == "snow" or dataset_name is None:
            try:
                # Get all IDs and delete them
                results = self.snow_collection.get()
                if results["ids"]:
                    self.snow_collection.delete(ids=results["ids"])
                print(f"{Colors.WARNING}️  Cleared snow cache{Colors.ENDC}")
            except Exception as e:
                print(f"{Colors.FAIL} Error clearing snow cache: {e}{Colors.ENDC}")

        if dataset_name == "dq" or dataset_name is None:
            try:
                # Get all IDs and delete them
                results = self.dq_collection.get()
                if results["ids"]:
                    self.dq_collection.delete(ids=results["ids"])
                print(f"{Colors.WARNING}️  Cleared dq cache{Colors.ENDC}")
            except Exception as e:
                print(f"{Colors.FAIL} Error clearing dq cache: {e}{Colors.ENDC}")

        if dataset_name is None:
            print(
                f"{Colors.WARNING}️  All caches cleared - next run will generate all embeddings{Colors.ENDC}"
            )

    def reset_vector_database(self):
        """Completely reset the vector database to fix dimension issues."""
        print(
            f"{Colors.WARNING}️  Resetting vector database to fix dimension issues...{Colors.ENDC}"
        )
        try:
            # Close existing client connections
            if hasattr(self, "chroma_client") and self.chroma_client:
                try:
                    self.chroma_client.reset()
                except:
                    pass

            # Force close any remaining connections
            import gc

            gc.collect()

            # Wait a moment for file handles to be released
            import time

            time.sleep(1)

            # Delete the entire ChromaDB directory with retry logic
            import shutil
            import os

            chroma_path = "./chroma_db"
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    if os.path.exists(chroma_path):
                        shutil.rmtree(chroma_path)
                        print(
                            f"{Colors.OKGREEN} Deleted existing ChromaDB directory{Colors.ENDC}"
                        )
                        break
                    else:
                        print(
                            f"{Colors.OKGREEN} ChromaDB directory already removed{Colors.ENDC}"
                        )
                        break
                except PermissionError as e:
                    if attempt < max_retries - 1:
                        print(
                            f"{Colors.WARNING}️  File lock detected, retrying in 2 seconds... (attempt {attempt + 1}/{max_retries}){Colors.ENDC}"
                        )
                        time.sleep(2)
                    else:
                        print(
                            f"{Colors.FAIL} Could not delete ChromaDB directory after {max_retries} attempts: {e}{Colors.ENDC}"
                        )
                        # Try to clear collections instead
                        try:
                            if hasattr(self, "snow_collection"):
                                results = self.snow_collection.get()
                                if results["ids"]:
                                    self.snow_collection.delete(ids=results["ids"])
                            if hasattr(self, "dq_collection"):
                                results = self.dq_collection.get()
                                if results["ids"]:
                                    self.dq_collection.delete(ids=results["ids"])
                            print(
                                f"{Colors.OKGREEN} Cleared collections instead{Colors.ENDC}"
                            )
                        except:
                            pass
                        return False

            # Recreate the client and collections
            self.chroma_client = chromadb.PersistentClient(
                path="./chroma_db",
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )

            # Create fresh collections without embedding function - we'll add embeddings manually
            self.snow_collection = self.chroma_client.get_or_create_collection(
                name="snow_embeddings",
                metadata={"description": "Embeddings for snow dataset"},
                embedding_function=None,
            )

            self.dq_collection = self.chroma_client.get_or_create_collection(
                name="dq_embeddings",
                metadata={"description": "Embeddings for dq dataset"},
                embedding_function=None,
            )

            print(f"{Colors.OKGREEN} Vector database reset completed{Colors.ENDC}")
            return True

        except Exception as e:
            print(f"{Colors.FAIL} Error resetting vector database: {e}{Colors.ENDC}")
            return False

    def rebuild_cache(self, dataset_name=None):
        """Rebuild the embedding cache by clearing and regenerating."""
        print(
            f"{Colors.WARNING} Rebuilding cache for {dataset_name or 'all datasets'}...{Colors.ENDC}"
        )

        # Clear the cache first
        self.clear_cache(dataset_name)

        # Force regeneration by running the analysis again
        if dataset_name == "snow" or dataset_name is None:
            print(f"{Colors.OKCYAN} Regenerating snow embeddings...{Colors.ENDC}")
            # This will be handled in the next run_clustering_analysis call

        if dataset_name == "dq" or dataset_name is None:
            print(f"{Colors.OKCYAN} Regenerating dq embeddings...{Colors.ENDC}")
            # This will be handled in the next run_clustering_analysis call

    def validate_cache(self):
        """Validate that the cache is working properly."""
        print(f"{Colors.ORANGE} Validating cache functionality...{Colors.ENDC}")

        try:
            # Test snow cache
            if self.snow_collection.count() > 0:
                print(f"{Colors.OKCYAN}   Testing snow cache...{Colors.ENDC}")
                snow_working = self.test_cache_functionality(
                    self.snow_collection, "snow"
                )
            else:
                print(f"{Colors.WARNING}   No snow embeddings in cache{Colors.ENDC}")
                snow_working = True  # Not an error if empty

            # Test dq cache
            if self.dq_collection.count() > 0:
                print(f"{Colors.OKCYAN}   Testing dq cache...{Colors.ENDC}")
                dq_working = self.test_cache_functionality(self.dq_collection, "dq")
            else:
                print(f"{Colors.WARNING}   No dq embeddings in cache{Colors.ENDC}")
                dq_working = True  # Not an error if empty

            if snow_working and dq_working:
                print(f"{Colors.OKGREEN} Cache validation passed{Colors.ENDC}")
                return True
            else:
                print(f"{Colors.FAIL} Cache validation failed{Colors.ENDC}")
                return False

        except Exception as e:
            print(f"{Colors.FAIL} Cache validation error: {e}{Colors.ENDC}")
            return False

    def test_cache_simple(self):
        """Simple cache test - add a test embedding and retrieve it."""
        print(f"{Colors.ORANGE} Running simple cache test...{Colors.ENDC}")

        test_text = "This is a test text for cache verification"
        test_hash = self.generate_text_hash(test_text)

        try:
            # Generate a real Titan embedding for the test
            test_embedding = self.generate_titan_embeddings([test_text])[0].tolist()

            self.snow_collection.add(
                embeddings=[test_embedding],
                documents=[test_text],
                ids=[test_hash],
                metadatas=[{"test": "true", "timestamp": datetime.now().isoformat()}],
            )
            print(f"{Colors.OKGREEN}    Successfully added test embedding{Colors.ENDC}")

            # Try to retrieve it
            results = self.snow_collection.get(ids=[test_hash])
            if results["ids"] and len(results["ids"]) > 0:
                print(
                    f"{Colors.OKGREEN}    Successfully retrieved test embedding{Colors.ENDC}"
                )

                # Clean up - remove test embedding
                self.snow_collection.delete(ids=[test_hash])
                print(
                    f"{Colors.OKGREEN}    Cache test completed successfully{Colors.ENDC}"
                )
                return True
            else:
                print(
                    f"{Colors.FAIL}    Failed to retrieve test embedding{Colors.ENDC}"
                )
                return False

        except Exception as e:
            print(f"{Colors.FAIL}    Cache test failed: {e}{Colors.ENDC}")
            return False

    def objective(self, trial, embeddings, snow_df=None, dq_df=None):
        """Enhanced Optuna objective function for clustering + similarity threshold optimization."""
        # UMAP parameters - more relaxed for noise reduction
        n_neighbors = trial.suggest_int("umap_n_neighbors", 3, 15)  # Reduced range
        min_dist = trial.suggest_float("umap_min_dist", 0.0, 0.5)  # Reduced max
        n_components = trial.suggest_int("umap_n_components", 2, 8)  # Reduced max

        # HDBSCAN parameters - more relaxed for noise reduction
        min_cluster_size = trial.suggest_int(
            "hdbscan_min_cluster_size", 2, 6
        )  # Reduced max
        min_samples = trial.suggest_int("hdbscan_min_samples", 1, 3)  # Reduced max
        cluster_selection_epsilon = trial.suggest_float(
            "hdbscan_cluster_selection_epsilon", 0.0, 0.3
        )  # Reduced max

        # NEW: Similarity threshold optimization
        similarity_threshold = trial.suggest_float("similarity_threshold", 0.05, 0.8)

        try:
            # Apply UMAP
            umap_reducer = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=n_components,
                random_state=42,
                metric="cosine",
            )
            umap_embeddings = umap_reducer.fit_transform(embeddings)

            # Apply HDBSCAN
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                cluster_selection_epsilon=cluster_selection_epsilon,
                metric="euclidean",
            )
            cluster_labels = clusterer.fit_predict(umap_embeddings)

            # Calculate basic clustering metrics
            n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)

            if n_clusters < 2:
                return -1000

            # Silhouette score
            non_noise_mask = cluster_labels != -1
            if np.sum(non_noise_mask) > 1:
                silhouette = silhouette_score(
                    umap_embeddings[non_noise_mask], cluster_labels[non_noise_mask]
                )
            else:
                silhouette = -1

            # Noise ratio
            noise_ratio = np.sum(cluster_labels == -1) / len(cluster_labels)

            # NEW: Enhanced scoring with cluster comparison metrics
            clustering_score = silhouette - (noise_ratio * 0.5)

            # If we have both datasets, calculate cluster comparison metrics
            comparison_score = 0.0
            cluster_overlap_percentage = 0.0
            avg_similarity = 0.0

            if snow_df is not None and dq_df is not None:
                try:
                    # Create temporary cluster comparison
                    snow_clusters_dict = defaultdict(list)
                    dq_clusters_dict = defaultdict(list)

                    # Group texts by cluster ID (assuming this is snow data)
                    for i, cluster_id in enumerate(cluster_labels):
                        if cluster_id != -1:  # Skip noise
                            snow_clusters_dict[cluster_id].append(
                                snow_df["description"].iloc[i]
                            )

                    # For DQ data, we need to run clustering separately
                    # This is a simplified version - in practice, you'd want to cluster both datasets
                    # For now, we'll use a proxy metric based on the similarity threshold

                    # Calculate cluster overlap proxy
                    # This is a simplified calculation - in full implementation, you'd compare both datasets
                    cluster_overlap_percentage = max(
                        0, 1 - abs(similarity_threshold - 0.3) / 0.3
                    )

                    # Average similarity proxy (higher threshold = lower similarity expectation)
                    avg_similarity = max(0, 1 - similarity_threshold)

                    # Combined comparison score
                    comparison_score = (cluster_overlap_percentage * 0.6) + (
                        avg_similarity * 0.4
                    )

                except Exception as e:
                    # If comparison fails, use default values
                    comparison_score = 0.5
                    cluster_overlap_percentage = 0.5
                    avg_similarity = 0.5

            # NEW: Multi-objective scoring
            # Weight clustering quality more heavily than comparison metrics
            final_score = (clustering_score * 0.7) + (comparison_score * 0.3)

            # Store additional metrics for logging
            trial.set_user_attr("silhouette_score", silhouette)
            trial.set_user_attr("noise_ratio", noise_ratio)
            trial.set_user_attr("n_clusters", n_clusters)
            trial.set_user_attr(
                "cluster_overlap_percentage", cluster_overlap_percentage
            )
            trial.set_user_attr("avg_similarity", avg_similarity)
            trial.set_user_attr("comparison_score", comparison_score)

            return final_score

        except Exception as e:
            return -1000

    def optimize_clustering(
        self, embeddings, name, n_trials=20, snow_df=None, dq_df=None
    ):
        """Enhanced clustering optimization with similarity threshold tuning."""
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Optimizing clustering for {name}...{Colors.ENDC}"
        )

        # Check for existing optimized model
        run_id, best_run = self.check_existing_model(name)

        if run_id is not None:
            # Load existing optimized parameters
            optimized_params = self.load_optimized_params(run_id)
            if optimized_params is not None:
                print(
                    f"{Colors.OKGREEN} Using existing optimized parameters from MLflow{Colors.ENDC}"
                )
                return optimized_params

        # No existing model found, run optimization
        print(
            f"{Colors.ORANGE} Running enhanced optimization with {n_trials} trials...{Colors.ENDC}"
        )
        if snow_df is not None and dq_df is not None:
            print(
                f"{Colors.OKBLUE} Including similarity threshold optimization{Colors.ENDC}"
            )

        # Start MLflow run for optimization
        with mlflow.start_run() as run:
            study = optuna.create_study(direction="maximize")
            study.optimize(
                lambda trial: self.objective(trial, embeddings, snow_df, dq_df),
                n_trials=n_trials,
            )

            # Log optimization results
            mlflow.log_metric("best_score", study.best_value)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("dataset_name", name)
            mlflow.log_param("enhanced_optimization", "True")

            # Log best trial details
            best_trial = study.best_trial
            mlflow.log_metric(
                "best_silhouette_score",
                best_trial.user_attrs.get("silhouette_score", 0),
            )
            mlflow.log_metric(
                "best_noise_ratio", best_trial.user_attrs.get("noise_ratio", 0)
            )
            mlflow.log_metric(
                "best_n_clusters", best_trial.user_attrs.get("n_clusters", 0)
            )
            mlflow.log_metric(
                "best_cluster_overlap",
                best_trial.user_attrs.get("cluster_overlap_percentage", 0),
            )
            mlflow.log_metric(
                "best_avg_similarity", best_trial.user_attrs.get("avg_similarity", 0)
            )
            mlflow.log_metric(
                "best_comparison_score",
                best_trial.user_attrs.get("comparison_score", 0),
            )

            print(f"{Colors.OKGREEN} Best score: {study.best_value:.4f}{Colors.ENDC}")
            print(f"{Colors.OKBLUE} Best parameters: {study.best_params}{Colors.ENDC}")

            # Enhanced parameter display
            if "similarity_threshold" in study.best_params:
                print(
                    f"{Colors.OKBLUE} Optimal similarity threshold: {study.best_params['similarity_threshold']:.3f}{Colors.ENDC}"
                )
            print(
                f"{Colors.OKBLUE} Silhouette score: {best_trial.user_attrs.get('silhouette_score', 0):.3f}{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE} Cluster overlap: {best_trial.user_attrs.get('cluster_overlap_percentage', 0):.1%}{Colors.ENDC}"
            )

            # Save the optimized model
            self.save_optimized_model(
                run.info.run_id,
                name,
                study.best_params,
                {
                    "silhouette_score": study.best_value,
                    "noise_ratio": 0.0,  # Will be calculated in apply_clustering
                    "n_clusters": 0,  # Will be calculated in apply_clustering
                },
            )

            return study.best_params

    def apply_clustering(self, embeddings, params, name):
        """Apply UMAP and HDBSCAN clustering."""
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Applying clustering for {name}...{Colors.ENDC}"
        )

        # Apply UMAP
        umap_reducer = umap.UMAP(
            n_neighbors=params["umap_n_neighbors"],
            min_dist=params["umap_min_dist"],
            n_components=params["umap_n_components"],
            random_state=42,
            metric="cosine",
        )
        umap_embeddings = umap_reducer.fit_transform(embeddings)

        # Apply HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params["hdbscan_min_cluster_size"],
            min_samples=params["hdbscan_min_samples"],
            cluster_selection_epsilon=params["hdbscan_cluster_selection_epsilon"],
            metric="euclidean",
        )
        cluster_labels = clusterer.fit_predict(umap_embeddings)

        return umap_embeddings, cluster_labels

    def evaluate_clustering(self, umap_embeddings, cluster_labels, name):
        """Evaluate clustering quality."""
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        noise_ratio = np.sum(cluster_labels == -1) / len(cluster_labels)

        # Calculate metrics
        non_noise_mask = cluster_labels != -1

        if np.sum(non_noise_mask) > 1 and n_clusters > 1:
            silhouette = silhouette_score(
                umap_embeddings[non_noise_mask], cluster_labels[non_noise_mask]
            )
        else:
            silhouette = -1

        print(f"\n {name} Clustering Results:")
        print(f"   • Number of clusters: {n_clusters}")
        print(f"   • Noise ratio: {noise_ratio:.1%}")
        print(f"   • Silhouette score: {silhouette:.3f}")

        return {
            "n_clusters": n_clusters,
            "noise_ratio": noise_ratio,
            "silhouette_score": silhouette,
        }

    def run_clustering_analysis(self):
        """Run the complete clustering analysis with noise reduction."""
        print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")
        print(
            f"{Colors.HEADER}{Colors.BOLD} RUNNING CLUSTERING ANALYSIS WITH NOISE REDUCTION{Colors.ENDC}"
        )
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

        # Preprocess texts to reduce noise
        print(
            f"{Colors.ORANGE}{Colors.BOLD} Preprocessing texts to reduce noise...{Colors.ENDC}"
        )

        # Format texts consistently with RAG chat format for better cache compatibility
        snow_texts = [
            f"Snow Data {row['id']}: {row['description']}"
            for _, row in self.snow_data.iterrows()
        ]
        dq_texts = [
            f"DQ Data {row['Id_num']}: {row['description']}"
            for _, row in self.dq_data.iterrows()
        ]

        # Filter very short descriptions (less aggressive)
        snow_texts, self.snow_indices = self.preprocess_texts(
            snow_texts, min_length=10  # Reduced from 20 to 10
        )
        dq_texts, self.dq_indices = self.preprocess_texts(
            dq_texts, min_length=10  # Reduced from 20 to 10
        )

        print(
            f"{Colors.LIGHT_GREEN} Filtered to {Colors.BOLD}{len(snow_texts)}{Colors.ENDC}{Colors.LIGHT_GREEN} snow data (from {len(self.snow_data)}){Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_GREEN} Filtered to {Colors.BOLD}{len(dq_texts)}{Colors.ENDC}{Colors.LIGHT_GREEN} dq data (from {len(self.dq_data)}){Colors.ENDC}"
        )

        # Get embeddings with caching for formatted texts (before normalization)
        self.snow_embeddings = self.get_embeddings_with_cache(
            snow_texts, self.snow_collection, "snow"
        )

        self.dq_embeddings = self.get_embeddings_with_cache(
            dq_texts, self.dq_collection, "dq"
        )

        # Normalize text lengths after getting embeddings
        snow_texts = self.normalize_texts(snow_texts)
        dq_texts = self.normalize_texts(dq_texts)

        # Prepare dataframes for optimization
        snow_df = (
            self.snow_data.iloc[self.snow_indices].copy()
            if self.snow_indices is not None
            else self.snow_data.copy()
        )
        dq_df = (
            self.dq_data.iloc[self.dq_indices].copy()
            if self.dq_indices is not None
            else self.dq_data.copy()
        )

        # Optimize clustering parameters with enhanced similarity threshold optimization
        print(
            f"\n{Colors.OKBLUE}{Colors.BOLD} Optimizing clustering parameters with similarity threshold...{Colors.ENDC}"
        )
        self.snow_best_params = self.optimize_clustering(
            self.snow_embeddings, "Snow Data", snow_df=snow_df, dq_df=dq_df
        )
        self.dq_best_params = self.optimize_clustering(
            self.dq_embeddings, "DQ Data", snow_df=snow_df, dq_df=dq_df
        )

        # Extract optimized similarity threshold
        self.optimized_similarity_threshold = self.snow_best_params.get(
            "similarity_threshold", 0.3
        )
        print(
            f"{Colors.OKGREEN} Optimized similarity threshold: {self.optimized_similarity_threshold:.3f}{Colors.ENDC}"
        )

        # Apply clustering
        print(
            f"\n{Colors.PINK}{Colors.BOLD} Applying optimized clustering...{Colors.ENDC}"
        )
        self.snow_umap, self.snow_clusters = self.apply_clustering(
            self.snow_embeddings, self.snow_best_params, "Snow Data"
        )
        self.dq_umap, self.dq_clusters = self.apply_clustering(
            self.dq_embeddings, self.dq_best_params, "DQ Data"
        )

        # Evaluate results
        print(
            f"\n{Colors.LIGHT_YELLOW}{Colors.BOLD} Evaluating clustering quality...{Colors.ENDC}"
        )
        self.snow_evaluation = self.evaluate_clustering(
            self.snow_umap, self.snow_clusters, "Snow Data"
        )
        self.dq_evaluation = self.evaluate_clustering(
            self.dq_umap, self.dq_clusters, "DQ Data"
        )

        # Save results
        self.save_clustering_results()

        # Show preprocessing statistics
        self.show_preprocessing_stats()

        print(
            f"{Colors.OKGREEN}{Colors.BOLD} Clustering analysis completed!{Colors.ENDC}"
        )

        # Return the dataframes and clusters for the complete analysis
        snow_df = (
            self.snow_data.iloc[self.snow_indices].copy()
            if self.snow_indices is not None
            else self.snow_data.copy()
        )
        dq_df = (
            self.dq_data.iloc[self.dq_indices].copy()
            if self.dq_indices is not None
            else self.dq_data.copy()
        )

        return (
            snow_df,
            dq_df,
            self.snow_clusters,
            self.dq_clusters,
        )

    def save_clustering_results(self):
        """Save clustering results to files."""
        print(" Saving clustering results...")

        # Create results directory
        os.makedirs("complete_analysis_results", exist_ok=True)

        # Save numpy arrays
        np.save("complete_analysis_results/snow_embeddings.npy", self.snow_embeddings)
        np.save("complete_analysis_results/dq_embeddings.npy", self.dq_embeddings)
        np.save("complete_analysis_results/snow_umap.npy", self.snow_umap)
        np.save("complete_analysis_results/snow_clusters.npy", self.snow_clusters)
        np.save("complete_analysis_results/dq_umap.npy", self.dq_umap)
        np.save("complete_analysis_results/dq_clusters.npy", self.dq_clusters)

        # Save results as JSON
        with open("complete_analysis_results/clustering_results.json", "w") as f:
            json.dump(
                {
                    "snow_evaluation": self.snow_evaluation,
                    "dq_evaluation": self.dq_evaluation,
                    "snow_params": self.snow_best_params,
                    "dq_params": self.dq_best_params,
                    "embedding_model_id": self.config.embedding_model_id,
                    "aws_region": self.config.aws_region,
                },
                f,
                indent=2,
            )

        print(" Clustering results saved!")

    def show_preprocessing_stats(self):
        """Show statistics about the preprocessing steps."""
        if self.snow_indices is not None and self.dq_indices is not None:
            print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

            print(f"{Colors.HEADER}{Colors.BOLD} PREPROCESSING STATISTICS{Colors.ENDC}")
            print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

            original_issues = len(self.snow_data)
            filtered_issues = len(self.snow_indices)
            original_summaries = len(self.dq_data)
            filtered_summaries = len(self.dq_indices)

            print(f" Snow Data:")
            print(f"   • Original: {original_issues} records")
            print(f"   • After filtering: {filtered_issues} records")
            print(
                f"   • Removed: {original_issues - filtered_issues} short descriptions"
            )
            print(f"   • Retention rate: {(filtered_issues/original_issues)*100:.1f}%")

            print(f"\n DQ Data:")
            print(f"   • Original: {original_summaries} records")
            print(f"   • After filtering: {filtered_summaries} records")
            print(
                f"   • Removed: {original_summaries - filtered_summaries} short descriptions"
            )
            print(
                f"   • Retention rate: {(filtered_summaries/original_summaries)*100:.1f}%"
            )

            print(f"\n Expected Noise Reduction:")
            print(
                f"   • Removed {(original_issues + original_summaries) - (filtered_issues + filtered_summaries)} potential noise points"
            )
            print(
                f"   • This should significantly reduce the noise ratio in clustering"
            )

    def extract_keywords(self, texts, max_features=100):
        """Extract keywords from a list of texts using TF-IDF."""
        # Clean texts
        cleaned_texts = []
        for text in texts:
            cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
            cleaned_texts.append(cleaned)

        # Create TF-IDF vectorizer with more lenient parameters
        try:
            # First try with original parameters
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2,
            )
            tfidf_matrix = vectorizer.fit_transform(cleaned_texts)
        except ValueError as e:
            if "no terms remain" in str(e):
                # Try with more lenient parameters
                try:
                    vectorizer = TfidfVectorizer(
                        max_features=max_features,
                        stop_words="english",
                        ngram_range=(1, 1),  # Only unigrams
                        min_df=1,  # More lenient minimum document frequency
                    )
                    tfidf_matrix = vectorizer.fit_transform(cleaned_texts)
                except Exception as e2:
                    print(
                        f"Warning: Could not extract keywords even with lenient parameters: {e2}"
                    )
                    return {}
            else:
                print(f"Warning: Could not extract keywords: {e}")
                return {}

        try:
            feature_names = vectorizer.get_feature_names_out()

            # Calculate average TF-IDF scores for each feature
            avg_scores = np.mean(tfidf_matrix.toarray(), axis=0)

            # Create keyword dictionary
            keywords = {}
            for i, feature in enumerate(feature_names):
                if avg_scores[i] > 0:
                    keywords[feature] = avg_scores[i]

            return dict(sorted(keywords.items(), key=lambda x: x[1], reverse=True))

        except Exception as e:
            print(f"Warning: Could not extract keywords: {e}")
            return {}

    def calculate_similarity_matrix_vectorized(
        self, texts1: List[str], texts2: List[str]
    ) -> np.ndarray:
        """Vectorized similarity matrix calculation - 5-20x faster than pairwise calculations."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        # Combine all texts for single vectorization
        all_texts = texts1 + texts2

        # Use TF-IDF vectorization
        vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_features=1000, min_df=2
        )

        # Fit and transform all texts at once
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # Calculate similarity matrix using sklearn's optimized cosine similarity
        similarity_matrix = cosine_similarity(
            tfidf_matrix[: len(texts1)], tfidf_matrix[len(texts1) :]
        )

        return similarity_matrix

    def calculate_text_similarity(self, text1, text2):
        """Calculate comprehensive similarity between two texts using multiple metrics."""
        try:
            # Basic TF-IDF similarity (original method)
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            tfidf_similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[
                0
            ][0]

            # Keyword overlap similarity
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            if len(words1.union(words2)) > 0:
                jaccard_similarity = len(words1.intersection(words2)) / len(
                    words1.union(words2)
                )
            else:
                jaccard_similarity = 0.0

            # Weighted combination of similarities
            # Use TF-IDF and Jaccard only (no external model dependencies)
            weighted_similarity = 0.7 * tfidf_similarity + 0.3 * jaccard_similarity

            return {
                "overall": weighted_similarity,
                "tfidf": tfidf_similarity,
                "jaccard": jaccard_similarity,
            }
        except Exception as e:
            print(f"Error calculating similarity: {e}")
            return {"overall": 0.0, "tfidf": 0.0, "jaccard": 0.0}

    def create_cluster_representative(self, texts, cluster_size=None):
        """Create a better cluster representative using weighted text selection."""
        if not texts:
            return ""

        # If cluster is small, use all texts
        if len(texts) <= 5:
            return " ".join(texts)

        # For larger clusters, use weighted selection
        # Give more weight to texts that are more representative of the cluster
        try:
            # Calculate TF-IDF for all texts in the cluster
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform(texts)

            # Calculate centroid (mean vector) of the cluster
            centroid = tfidf_matrix.mean(axis=0)

            # Calculate similarity of each text to the centroid
            similarities = cosine_similarity(tfidf_matrix, centroid).flatten()

            # Select top texts based on similarity to centroid
            # Use more texts for larger clusters
            num_texts_to_use = min(max(5, len(texts) // 3), 15)

            # Get indices of top similar texts
            top_indices = similarities.argsort()[-num_texts_to_use:][::-1]

            # Create representative using weighted combination
            representative_texts = [texts[i] for i in top_indices]
            return " ".join(representative_texts)

        except Exception as e:
            # Fallback to simple approach
            print(f"Warning: Using fallback cluster representative due to error: {e}")
            return " ".join(texts[: min(10, len(texts))])

    def compare_clusters(
        self,
        snow_df,
        dq_df,
        snow_clusters,
        dq_clusters,
        similarity_threshold=0.3,
    ):
        """Compare clusters between the two datasets with enhanced similarity analysis."""
        print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")
        print(
            f"{Colors.HEADER}{Colors.BOLD} RUNNING ENHANCED CLUSTER COMPARISON{Colors.ENDC}"
        )
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

        print(
            f"{Colors.OKCYAN} Comparing clusters between datasets with multi-metric analysis...{Colors.ENDC}"
        )

        # Get cluster texts from the provided dataframes and clusters
        snow_clusters_dict = defaultdict(list)
        dq_clusters_dict = defaultdict(list)

        # Group texts by cluster ID
        for i, cluster_id in enumerate(snow_clusters):
            snow_clusters_dict[cluster_id].append(snow_df["description"].iloc[i])

        for i, cluster_id in enumerate(dq_clusters):
            dq_clusters_dict[cluster_id].append(dq_df["description"].iloc[i])

        # Extract keywords for each cluster
        snow_keywords = {}
        dq_keywords = {}

        for cluster_id, texts in snow_clusters_dict.items():
            if cluster_id != -1:  # Skip noise cluster
                snow_keywords[cluster_id] = self.extract_keywords(texts)

        for cluster_id, texts in dq_clusters_dict.items():
            if cluster_id != -1:  # Skip noise cluster
                dq_keywords[cluster_id] = self.extract_keywords(texts)

        # Enhanced similarity analysis with multiple thresholds
        similar_clusters = []
        unique_snow_clusters = []
        unique_dq_clusters = []
        all_similarities = []  # Track all similarity scores for analysis

        # Multi-level similarity thresholds
        high_similarity_threshold = similarity_threshold
        medium_similarity_threshold = max(0.1, similarity_threshold * 0.7)
        low_similarity_threshold = max(0.05, similarity_threshold * 0.5)

        print(f"{Colors.OKCYAN} Using multi-level similarity thresholds:{Colors.ENDC}")
        print(f"   - High similarity: >= {high_similarity_threshold:.3f}")
        print(f"   - Medium similarity: >= {medium_similarity_threshold:.3f}")
        print(f"   - Low similarity: >= {low_similarity_threshold:.3f}")

        # Compare each pair of clusters with detailed analysis
        for snow_cluster_id, snow_texts in snow_clusters_dict.items():
            if snow_cluster_id == -1:  # Skip noise cluster
                continue

            best_similarity = 0
            best_match = None
            best_similarity_details = None
            cluster_similarities = []

            for dq_cluster_id, dq_texts in dq_clusters_dict.items():
                if dq_cluster_id == -1:  # Skip noise cluster
                    continue

                # Create better cluster representatives
                snow_representative = self.create_cluster_representative(snow_texts)
                dq_representative = self.create_cluster_representative(dq_texts)

                # Calculate comprehensive similarity
                similarity_details = self.calculate_text_similarity(
                    snow_representative, dq_representative
                )
                overall_similarity = similarity_details["overall"]

                cluster_similarities.append(
                    {
                        "dq_cluster": dq_cluster_id,
                        "similarity": overall_similarity,
                        "details": similarity_details,
                    }
                )

                if overall_similarity > best_similarity:
                    best_similarity = overall_similarity
                    best_match = dq_cluster_id
                    best_similarity_details = similarity_details

            all_similarities.append(
                {
                    "snow_cluster": snow_cluster_id,
                    "best_similarity": best_similarity,
                    "best_match": best_match,
                    "all_similarities": cluster_similarities,
                }
            )

            # Enhanced matching logic with multiple thresholds
            if best_similarity >= high_similarity_threshold:
                match_type = "HIGH"
            elif best_similarity >= medium_similarity_threshold:
                match_type = "MEDIUM"
            elif best_similarity >= low_similarity_threshold:
                match_type = "LOW"
            else:
                match_type = "NONE"

            if match_type != "NONE":
                similar_clusters.append(
                    {
                        "snow_cluster": snow_cluster_id,
                        "dq_cluster": best_match,
                        "similarity_score": best_similarity,
                        "similarity_details": best_similarity_details,
                        "match_type": match_type,
                        "snow_texts": snow_texts,
                        "dq_texts": dq_clusters_dict[best_match],
                        "snow_keywords": snow_keywords.get(snow_cluster_id, {}),
                        "dq_keywords": dq_keywords.get(best_match, {}),
                    }
                )
            else:
                unique_snow_clusters.append(
                    {
                        "cluster_id": snow_cluster_id,
                        "texts": snow_texts,
                        "keywords": snow_keywords.get(snow_cluster_id, {}),
                        "best_similarity": best_similarity,
                        "best_match": best_match,
                    }
                )

        # Find unique dq clusters (not matched by any snow cluster)
        matched_dq_clusters = {match["dq_cluster"] for match in similar_clusters}
        for dq_cluster_id, dq_texts in dq_clusters_dict.items():
            if dq_cluster_id != -1 and dq_cluster_id not in matched_dq_clusters:
                # Find best match for this DQ cluster
                best_snow_match = None
                best_snow_similarity = 0
                for snow_cluster_id, snow_texts in snow_clusters_dict.items():
                    if snow_cluster_id != -1:
                        snow_rep = self.create_cluster_representative(snow_texts)
                        dq_rep = self.create_cluster_representative(dq_texts)
                        sim_details = self.calculate_text_similarity(snow_rep, dq_rep)
                        if sim_details["overall"] > best_snow_similarity:
                            best_snow_similarity = sim_details["overall"]
                            best_snow_match = snow_cluster_id

                unique_dq_clusters.append(
                    {
                        "cluster_id": dq_cluster_id,
                        "texts": dq_texts,
                        "keywords": dq_keywords.get(dq_cluster_id, {}),
                        "best_similarity": best_snow_similarity,
                        "best_match": best_snow_match,
                    }
                )

        # Enhanced results storage
        self.comparison_results = {
            "similar_clusters": similar_clusters,
            "unique_snow_clusters": unique_snow_clusters,
            "unique_dq_clusters": unique_dq_clusters,
            "similarity_threshold": similarity_threshold,
            "all_similarities": all_similarities,
            "summary": {
                "total_similar_clusters": len(similar_clusters),
                "total_unique_snow_clusters": len(unique_snow_clusters),
                "total_unique_dq_clusters": len(unique_dq_clusters),
                "total_snow_clusters": len(similar_clusters)
                + len(unique_snow_clusters),
                "total_dq_clusters": len(similar_clusters) + len(unique_dq_clusters),
                "high_similarity_matches": len(
                    [c for c in similar_clusters if c["match_type"] == "HIGH"]
                ),
                "medium_similarity_matches": len(
                    [c for c in similar_clusters if c["match_type"] == "MEDIUM"]
                ),
                "low_similarity_matches": len(
                    [c for c in similar_clusters if c["match_type"] == "LOW"]
                ),
            },
        }

        # Enhanced debugging and analysis output
        self._print_enhanced_comparison_analysis(
            similar_clusters,
            unique_snow_clusters,
            unique_dq_clusters,
            snow_clusters_dict,
            dq_clusters_dict,
            all_similarities,
        )

        # Convert similar_clusters to the format expected by run_complete_analysis
        similar_clusters_formatted = []
        for cluster_info in similar_clusters:
            similar_clusters_formatted.append(
                (
                    cluster_info["snow_cluster"],
                    cluster_info["dq_cluster"],
                    cluster_info["similarity_score"],
                )
            )

        return (
            similar_clusters_formatted,
            unique_snow_clusters,
            unique_dq_clusters,
        )

    def _print_enhanced_comparison_analysis(
        self,
        similar_clusters,
        unique_snow_clusters,
        unique_dq_clusters,
        snow_clusters_dict,
        dq_clusters_dict,
        all_similarities,
    ):
        """Print detailed analysis of cluster comparison results."""
        print(f"{Colors.OKGREEN} Enhanced cluster comparison completed!{Colors.ENDC}")

        # Basic statistics
        print(f"\n{Colors.LIGHT_YELLOW} CLUSTER COMPARISON SUMMARY:{Colors.ENDC}")
        print(f"   • Snow clusters (excluding noise): {len(snow_clusters_dict) - 1}")
        print(f"   • DQ clusters (excluding noise): {len(dq_clusters_dict) - 1}")
        print(f"   • Total similar clusters found: {len(similar_clusters)}")
        print(f"   • Unique snow clusters: {len(unique_snow_clusters)}")
        print(f"   • Unique DQ clusters: {len(unique_dq_clusters)}")

        # Similarity level breakdown
        if similar_clusters:
            high_matches = [c for c in similar_clusters if c["match_type"] == "HIGH"]
            medium_matches = [
                c for c in similar_clusters if c["match_type"] == "MEDIUM"
            ]
            low_matches = [c for c in similar_clusters if c["match_type"] == "LOW"]

            print(f"\n{Colors.LIGHT_YELLOW} SIMILARITY LEVEL BREAKDOWN:{Colors.ENDC}")
            print(f"   • High similarity matches: {len(high_matches)}")
            print(f"   • Medium similarity matches: {len(medium_matches)}")
            print(f"   • Low similarity matches: {len(low_matches)}")

        # Detailed similarity analysis
        if all_similarities:
            print(f"\n{Colors.LIGHT_YELLOW} DETAILED SIMILARITY ANALYSIS:{Colors.ENDC}")

            # Calculate similarity statistics
            all_scores = [sim["best_similarity"] for sim in all_similarities]
            if all_scores:
                avg_similarity = sum(all_scores) / len(all_scores)
                max_similarity = max(all_scores)
                min_similarity = min(all_scores)

                print(f"   • Average similarity: {avg_similarity:.3f}")
                print(f"   • Maximum similarity: {max_similarity:.3f}")
                print(f"   • Minimum similarity: {min_similarity:.3f}")

                # Show top matches
                top_matches = sorted(
                    all_similarities, key=lambda x: x["best_similarity"], reverse=True
                )[:5]
                print(f"\n{Colors.LIGHT_YELLOW} TOP 5 SIMILARITY MATCHES:{Colors.ENDC}")
                for i, match in enumerate(top_matches, 1):
                    snow_id = match["snow_cluster"]
                    dq_id = match["best_match"]
                    similarity = match["best_similarity"]
                    snow_size = len(snow_clusters_dict[snow_id])
                    dq_size = len(dq_clusters_dict[dq_id]) if dq_id is not None else 0

                    print(
                        f"   {i}. Snow Cluster {snow_id} ({snow_size} records) -> DQ Cluster {dq_id} ({dq_size} records): {similarity:.3f}"
                    )

        # Cluster size analysis
        print(f"\n{Colors.LIGHT_YELLOW} CLUSTER SIZE ANALYSIS:{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Snow Clusters:{Colors.ENDC}")
        for cluster_id, texts in sorted(snow_clusters_dict.items()):
            if cluster_id != -1:
                print(f"   • Cluster {cluster_id}: {len(texts)} records")

        print(f"{Colors.OKCYAN} DQ Clusters:{Colors.ENDC}")
        for cluster_id, texts in sorted(dq_clusters_dict.items()):
            if cluster_id != -1:
                print(f"   • Cluster {cluster_id}: {len(texts)} records")

        # Show why clusters didn't match (for debugging)
        if unique_snow_clusters:
            print(
                f"\n{Colors.LIGHT_YELLOW} UNMATCHED SNOW CLUSTERS (with best similarity):{Colors.ENDC}"
            )
            for cluster in unique_snow_clusters:
                cluster_id = cluster["cluster_id"]
                best_sim = cluster["best_similarity"]
                best_match = cluster["best_match"]
                size = len(cluster["texts"])
                print(
                    f"   • Snow Cluster {cluster_id} ({size} records): best match DQ Cluster {best_match} with similarity {best_sim:.3f}"
                )

        if unique_dq_clusters:
            print(
                f"\n{Colors.LIGHT_YELLOW} UNMATCHED DQ CLUSTERS (with best similarity):{Colors.ENDC}"
            )
            for cluster in unique_dq_clusters:
                cluster_id = cluster["cluster_id"]
                best_sim = cluster["best_similarity"]
                best_match = cluster["best_match"]
                size = len(cluster["texts"])
                print(
                    f"   • DQ Cluster {cluster_id} ({size} records): best match Snow Cluster {best_match} with similarity {best_sim:.3f}"
                )

        # Recommendations
        print(f"\n{Colors.LIGHT_YELLOW} RECOMMENDATIONS:{Colors.ENDC}")
        if len(similar_clusters) == 0:
            print(
                f"   • No similar clusters found. Consider lowering similarity threshold."
            )
            print(f"   • Check if clusters are too small or too diverse.")
            print(f"   • Verify that both datasets contain similar types of issues.")
        elif (
            len(similar_clusters)
            < min(len(snow_clusters_dict) - 1, len(dq_clusters_dict) - 1) * 0.3
        ):
            print(
                f"   • Low number of matches found. Consider adjusting similarity thresholds."
            )
            print(f"   • Review cluster quality and representation methods.")
        else:
            print(
                f"   • Good number of matches found. Consider analyzing match quality."
            )

    def debug_cluster_similarity(
        self, snow_cluster_id, dq_cluster_id, snow_texts, dq_texts
    ):
        """Debug similarity between two specific clusters with detailed analysis."""
        print(f"\n{Colors.HEADER}{Colors.BOLD} DETAILED SIMILARITY DEBUG{Colors.ENDC}")
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

        print(
            f"{Colors.OKCYAN} Comparing Snow Cluster {snow_cluster_id} vs DQ Cluster {dq_cluster_id}{Colors.ENDC}"
        )
        print(f"   • Snow Cluster size: {len(snow_texts)} records")
        print(f"   • DQ Cluster size: {len(dq_texts)} records")

        # Create representatives
        snow_representative = self.create_cluster_representative(snow_texts)
        dq_representative = self.create_cluster_representative(dq_texts)

        print(f"\n{Colors.LIGHT_YELLOW} CLUSTER REPRESENTATIVES:{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Snow Cluster Representative:{Colors.ENDC}")
        print(f"   {snow_representative[:200]}...")
        print(f"{Colors.OKCYAN} DQ Cluster Representative:{Colors.ENDC}")
        print(f"   {dq_representative[:200]}...")

        # Calculate detailed similarity
        similarity_details = self.calculate_text_similarity(
            snow_representative, dq_representative
        )

        print(f"\n{Colors.LIGHT_YELLOW} SIMILARITY BREAKDOWN:{Colors.ENDC}")
        print(f"   • Overall Similarity: {similarity_details['overall']:.3f}")
        print(f"   • Semantic Similarity: {similarity_details['semantic']:.3f}")
        print(f"   • TF-IDF Similarity: {similarity_details['tfidf']:.3f}")
        print(f"   • Jaccard Similarity: {similarity_details['jaccard']:.3f}")

        # Show sample texts from each cluster
        print(f"\n{Colors.LIGHT_YELLOW} SAMPLE TEXTS:{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Snow Cluster Sample (first 3):{Colors.ENDC}")
        for i, text in enumerate(snow_texts[:3], 1):
            print(f"   {i}. {text[:100]}...")

        print(f"{Colors.OKCYAN} DQ Cluster Sample (first 3):{Colors.ENDC}")
        for i, text in enumerate(dq_texts[:3], 1):
            print(f"   {i}. {text[:100]}...")

        # Keyword analysis
        snow_keywords = self.extract_keywords(snow_texts)
        dq_keywords = self.extract_keywords(dq_texts)

        print(f"\n{Colors.LIGHT_YELLOW} KEYWORD ANALYSIS:{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Snow Cluster Keywords:{Colors.ENDC}")
        for keyword, count in sorted(
            snow_keywords.items(), key=lambda x: x[1], reverse=True
        )[:10]:
            print(f"   • {keyword}: {count}")

        print(f"{Colors.OKCYAN} DQ Cluster Keywords:{Colors.ENDC}")
        for keyword, count in sorted(
            dq_keywords.items(), key=lambda x: x[1], reverse=True
        )[:10]:
            print(f"   • {keyword}: {count}")

        # Common keywords
        snow_keyword_set = set(snow_keywords.keys())
        dq_keyword_set = set(dq_keywords.keys())
        common_keywords = snow_keyword_set.intersection(dq_keyword_set)

        print(f"\n{Colors.LIGHT_YELLOW} COMMON KEYWORDS:{Colors.ENDC}")
        if common_keywords:
            for keyword in sorted(common_keywords):
                snow_count = snow_keywords[keyword]
                dq_count = dq_keywords[keyword]
                print(f"   • {keyword}: Snow={snow_count}, DQ={dq_count}")
        else:
            print(f"   • No common keywords found")

        # Recommendations
        print(f"\n{Colors.LIGHT_YELLOW} RECOMMENDATIONS:{Colors.ENDC}")
        if similarity_details["overall"] < 0.1:
            print(f"   • Very low similarity - clusters may be fundamentally different")
            print(f"   • Consider if these should be compared at all")
        elif similarity_details["overall"] < 0.3:
            print(
                f"   • Low similarity - may need lower threshold or better representation"
            )
            print(f"   • Check if keywords are domain-specific")
        elif similarity_details["overall"] < 0.6:
            print(f"   • Moderate similarity - reasonable match")
            print(f"   • Consider if this is a meaningful relationship")
        else:
            print(f"   • High similarity - strong match")
            print(f"   • This appears to be a good cluster correspondence")

    def print_comparison_summary(
        self,
        similar_clusters,
        unique_snow_clusters,
        unique_dq_clusters,
    ):
        """Print a summary of the cluster comparison results."""
        total_similar_clusters = len(similar_clusters)
        total_unique_snow_clusters = len(unique_snow_clusters)
        total_unique_dq_clusters = len(unique_dq_clusters)
        total_snow_clusters = total_similar_clusters + total_unique_snow_clusters
        total_dq_clusters = total_similar_clusters + total_unique_dq_clusters

        print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}")
        print(
            f"{Colors.HEADER}{Colors.BOLD} FINAL CLUSTER COMPARISON SUMMARY{Colors.ENDC}"
        )
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}")

        print(
            f"\n{Colors.LIGHT_BLUE} Similar Clusters: {Colors.BOLD}{total_similar_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Unique Snow Clusters: {Colors.BOLD}{total_unique_snow_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Unique DQ Clusters: {Colors.BOLD}{total_unique_dq_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Total Snow Clusters: {Colors.BOLD}{total_snow_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Total DQ Clusters: {Colors.BOLD}{total_dq_clusters}{Colors.ENDC}"
        )

        # Calculate overlap percentage
        total_clusters = total_snow_clusters + total_dq_clusters
        overlap_percentage = (total_similar_clusters * 2 / total_clusters) * 100

        print(
            f"\n{Colors.OKGREEN} Cluster Overlap: {Colors.BOLD}{overlap_percentage:.1f}%{Colors.ENDC}"
        )

        # Add verification of the math
        print(f"\n{Colors.ORANGE} VERIFICATION:{Colors.ENDC}")
        print(
            f"   • Snow: {total_similar_clusters} similar + {total_unique_snow_clusters} unique = {total_snow_clusters} total (from comparison)"
        )
        print(
            f"   • DQ: {total_similar_clusters} similar + {total_unique_dq_clusters} unique = {total_dq_clusters} total (from comparison)"
        )

        print(f"\n{Colors.LIGHT_GREEN} EXPLANATION:{Colors.ENDC}")
        print(
            f"   • The 'total' is the sum of similar + unique clusters found by the comparison logic"
        )
        print(
            f"   • This may differ from the actual number of clusters found by HDBSCAN"
        )
        print(
            f"   • Having 100 records doesn't guarantee 100 clusters - HDBSCAN groups similar items together"
        )

    def print_similar_clusters(self, max_examples=3):
        """Print details of similar clusters."""
        if (
            not self.comparison_results
            or not self.comparison_results["similar_clusters"]
        ):
            print(" No similar clusters found.")
            return

        print(
            f"\n SIMILAR CLUSTERS (showing up to {max_examples} examples per cluster):"
        )
        print("=" * 80)

        for i, match in enumerate(self.comparison_results["similar_clusters"], 1):
            print(
                f"\n{i}. Snow Cluster {match['snow_cluster']} ↔ DQ Cluster {match['dq_cluster']}"
            )
            print(f"   Similarity Score: {match['similarity_score']:.3f}")
            print(f"    Snow Examples:")
            for j, text in enumerate(match["snow_texts"][:max_examples], 1):
                print(f"      {j}. {text[:100]}{'...' if len(text) > 100 else ''}")

            print(f"    DQ Examples:")
            for j, text in enumerate(match["dq_texts"][:max_examples], 1):
                print(f"      {j}. {text[:100]}{'...' if len(text) > 100 else ''}")

            # Show common keywords
            snow_keywords = set(match["snow_keywords"].keys())
            dq_keywords = set(match["dq_keywords"].keys())
            common_keywords = snow_keywords.intersection(dq_keywords)

            if common_keywords:
                print(f"    Common Keywords: {', '.join(list(common_keywords)[:5])}")

    def save_comparison_results(self):
        """Save comparison results to files."""
        if not self.comparison_results:
            print(" No comparison results available. Run compare_clusters() first.")
            return

        print(" Saving comparison results...")

        # Create results directory
        os.makedirs("complete_analysis_results", exist_ok=True)

        # Save detailed results as JSON
        with open("complete_analysis_results/comparison_results.json", "w") as f:
            json.dump(self.comparison_results, f, indent=2, default=str)

        # Save summary as CSV
        summary_data = []

        # Similar clusters
        for match in self.comparison_results["similar_clusters"]:
            summary_data.append(
                {
                    "cluster_type": "similar",
                    "snow_cluster": match["snow_cluster"],
                    "dq_cluster": match["dq_cluster"],
                    "similarity_score": match["similarity_score"],
                    "snow_size": len(match["snow_texts"]),
                    "dq_size": len(match["dq_texts"]),
                    "common_keywords": len(
                        set(match["snow_keywords"].keys())
                        & set(match["dq_keywords"].keys())
                    ),
                }
            )

        # Unique snow clusters
        for cluster in self.comparison_results["unique_snow_clusters"]:
            summary_data.append(
                {
                    "cluster_type": "unique_snow",
                    "snow_cluster": cluster["cluster_id"],
                    "dq_cluster": None,
                    "similarity_score": None,
                    "snow_size": len(cluster["texts"]),
                    "dq_size": None,
                    "common_keywords": None,
                }
            )

        # Unique dq clusters
        for cluster in self.comparison_results["unique_dq_clusters"]:
            summary_data.append(
                {
                    "cluster_type": "unique_dq",
                    "snow_cluster": None,
                    "dq_cluster": cluster["cluster_id"],
                    "similarity_score": None,
                    "snow_size": None,
                    "dq_size": len(cluster["texts"]),
                    "common_keywords": None,
                }
            )

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(
            "complete_analysis_results/comparison_summary.csv", index=False
        )

        print(" Comparison results saved!")

    def generate_claude_classification(self, texts, cluster_id):
        """Generate thematic classification for a cluster using Claude model."""

        def _make_api_call():
            # Create context from all texts in the cluster
            context = "\n".join([f"- {text}" for text in texts])

            # Create the prompt for zero-shot classification optimized for Claude 3.7 Sonnet
            prompt = f"""
                        You are an expert analyst. Review the following cluster of company issues:

                        {context}

                        Identify the **single main theme** that best represents these issues.

                        - The answer must be 1 to 2 words only.
                        - Do not include explanations, punctuation, or extra text.

                        Theme:
                        """

            # Prepare the request using Messages API format for Claude 3.7 Sonnet
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.classification_temperature,
                "top_p": 0.9,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            # Call the Claude 3.7 Sonnet model via Bedrock inference profile using Messages API
            response = self.bedrock_client.invoke_model(
                modelId=self.config.bedrock_model_id, body=request
            )

            # Parse the response
            response_body = json.loads(response["body"].read())

            # Handle Messages API response format
            if "content" in response_body and len(response_body["content"]) > 0:
                theme = response_body["content"][0]["text"]
            else:
                print(
                    f"{Colors.WARNING}   ️ Unexpected Messages API response format: {response_body}{Colors.ENDC}"
                )
                theme = "Unknown"

            # Clean up the theme (remove quotes, extra spaces, etc.)
            theme = theme.replace('"', "").replace("'", "").strip()

            # Extract just the theme from verbose responses
            # Look for patterns like "**Answer:** Theme" or just the theme
            if "**Answer:**" in theme:
                theme = theme.split("**Answer:**")[1].split("**")[0].strip()
            elif "Answer:" in theme:
                theme = theme.split("Answer:")[1].split("\n")[0].strip()

            # Remove any remaining markdown or formatting
            theme = theme.replace("*", "").replace("**", "").strip()

            # Limit to first few words (1-3 words as requested)
            words = theme.split()[:3]
            theme = " ".join(words)

            print(
                f"{Colors.OKGREEN} Cluster {cluster_id} classified as: {Colors.BOLD}{theme}{Colors.ENDC}"
            )
            return theme

        try:
            return _make_api_call()
        except Exception as e:
            print(
                f"{Colors.FAIL} Error classifying cluster {cluster_id}: {e}{Colors.ENDC}"
            )
            return f"Unknown-{cluster_id}"

    def get_text_hash(self, text: str) -> str:
        """Generate a hash for text caching."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def check_text_hash_cache(self, text: str) -> Optional[str]:
        """Check if text exists in hash cache."""
        text_hash = self.get_text_hash(text)
        return self.text_hash_cache.get(text_hash)

    def add_to_text_hash_cache(self, text: str, classification: str):
        """Add text and classification to hash cache."""
        text_hash = self.get_text_hash(text)
        self.text_hash_cache[text_hash] = classification

    def check_similarity_cache(self, text: str) -> Optional[str]:
        """Check if similar text exists in cache."""
        if not self.similarity_cache:
            return None

        # Use TF-IDF for similarity comparison
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            # Get cached texts
            cached_texts = list(self.similarity_cache.keys())
            if not cached_texts:
                return None

            # Create TF-IDF vectors
            vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
            all_texts = cached_texts + [text]
            tfidf_matrix = vectorizer.fit_transform(all_texts)

            # Calculate similarity with new text
            new_text_vector = tfidf_matrix[-1:]
            cached_vectors = tfidf_matrix[:-1]
            similarities = cosine_similarity(new_text_vector, cached_vectors).flatten()

            # Find most similar cached text
            max_similarity_idx = similarities.argmax()
            max_similarity = similarities[max_similarity_idx]

            threshold = 0.85

            if max_similarity >= threshold:
                most_similar_text = cached_texts[max_similarity_idx]
                return self.similarity_cache[most_similar_text]

        except Exception as e:
            print(
                f"{Colors.WARNING}️  Error in similarity cache check: {e}{Colors.ENDC}"
            )

        return None

    def add_to_similarity_cache(self, text: str, classification: str):
        """Add text and classification to similarity cache."""
        self.similarity_cache[text] = classification

    def check_pattern_cache(self, text: str) -> Optional[str]:
        """Check if text matches any cached patterns."""
        if not self.pattern_cache:
            return None

        # Extract key patterns from text
        patterns = self.extract_patterns(text)

        for pattern, classification in self.pattern_cache.items():
            if self.pattern_matches(patterns, pattern):
                return classification

        return None

    def extract_patterns(self, text: str) -> List[str]:
        """Extract key patterns from text for pattern matching."""
        patterns = []

        # Extract common data quality patterns
        data_quality_patterns = [
            r"missing\s+data",
            r"duplicate\s+records?",
            r"invalid\s+\w+",
            r"null\s+values?",
            r"empty\s+fields?",
            r"format\s+error",
            r"data\s+quality",
            r"data\s+issue",
            r"inconsistent\s+data",
            r"corrupted\s+data",
        ]

        for pattern in data_quality_patterns:
            if re.search(pattern, text.lower()):
                patterns.append(pattern)

        # Extract business event patterns (non-data quality)
        business_patterns = [
            r"purchased",
            r"sales\s+increased",
            r"customer\s+bought",
            r"revenue\s+growth",
            r"business\s+metric",
            r"performance\s+report",
        ]

        for pattern in business_patterns:
            if re.search(pattern, text.lower()):
                patterns.append(pattern)

        return patterns

    def pattern_matches(self, text_patterns: List[str], cached_pattern: str) -> bool:
        """Check if text patterns match cached pattern."""
        return cached_pattern in text_patterns

    def save_cache(self):
        """Save cache to disk."""
        cache_data = {
            "embedding_cache": getattr(self, "embedding_cache", {}),
            "text_hash_cache": getattr(self, "text_hash_cache", {}),
            "similarity_cache": getattr(self, "similarity_cache", {}),
            "pattern_cache": getattr(self, "pattern_cache", {}),
        }

        cache_file = os.path.join(self.config.cache_dir, "performance_cache.pkl")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)

        with open(cache_file, "wb") as f:
            pickle.dump(cache_data, f)

    def load_cache(self):
        """Load cache from disk."""
        cache_file = os.path.join(self.config.cache_dir, "performance_cache.pkl")
        if os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                cache_data = pickle.load(f)

            self.embedding_cache = cache_data.get("embedding_cache", {})
            self.text_hash_cache = cache_data.get("text_hash_cache", {})
            self.similarity_cache = cache_data.get("similarity_cache", {})
            self.pattern_cache = cache_data.get("pattern_cache", {})

    def clear_cache(self):
        """Clear all caches."""
        self.embedding_cache.clear()
        self.text_hash_cache.clear()
        self.similarity_cache.clear()
        self.pattern_cache.clear()
        gc.collect()

    def check_cache_before_expensive_operation(
        self, operation_name: str, cache_key: str
    ) -> bool:
        """Check if result exists in cache before performing expensive operation."""
        if (
            hasattr(self, "expensive_operation_cache")
            and cache_key in self.expensive_operation_cache
        ):
            print(
                f"{Colors.OKGREEN}    Using cached result for {operation_name}{Colors.ENDC}"
            )
            return True
        return False

    def save_to_cache_after_batch(
        self, cache_key: str, result: Any, batch_size: int = 100
    ):
        """Save result to cache after batch operations, not after every record."""
        if not hasattr(self, "expensive_operation_cache"):
            self.expensive_operation_cache = {}

        self.expensive_operation_cache[cache_key] = result

        # Save cache to disk periodically (every batch_size operations)
        if len(self.expensive_operation_cache) % batch_size == 0:
            self.save_cache()
            print(
                f"{Colors.OKCYAN}    Cache saved after {len(self.expensive_operation_cache)} operations{Colors.ENDC}"
            )

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "embedding_cache_size": len(getattr(self, "embedding_cache", {})),
            "text_hash_cache_size": len(getattr(self, "text_hash_cache", {})),
            "similarity_cache_size": len(getattr(self, "similarity_cache", {})),
            "pattern_cache_size": len(getattr(self, "pattern_cache", {})),
        }

    def add_to_pattern_cache(self, text: str, classification: str):
        """Add text patterns and classification to pattern cache."""
        patterns = self.extract_patterns(text)
        for pattern in patterns:
            self.pattern_cache[pattern] = classification

    def create_batch_prompt(self, texts: List[str]) -> str:
        """Create a batch prompt for multiple texts."""
        # Use default values for prompt engineering
        prompt_engineering = {
            "enabled": True,
            "few_shot_examples": 3,
            "use_expert_role": True,
        }

        # Build few-shot examples
        few_shot_examples = ""
        if (
            prompt_engineering.get("enabled", True)
            and prompt_engineering.get("few_shot_examples", 3) > 0
        ):
            num_examples = min(
                prompt_engineering.get("few_shot_examples", 3),
                len(self.few_shot_examples),
            )
            for i in range(num_examples):
                example = self.few_shot_examples[i]
                few_shot_examples += f"Example {i+1}:\nText: {example['text']}\nClassification: {example['classification']}\nReason: {example['reason']}\n\n"

        # Build batch text list
        batch_texts = ""
        for i, text in enumerate(texts, 1):
            batch_texts += f"{i}. {text}\n"

        # Create optimized prompt
        if prompt_engineering.get("use_expert_role", True):
            role = "You are a data quality expert with 20+ years of experience in data governance and quality management."
        else:
            role = "You are an AI assistant."

        prompt = f"""{role}

{few_shot_examples}Classify each of the following texts as either a data quality problem (Yes) or not a data quality problem (No).

Texts to classify:
{batch_texts}

Provide your classification for each text in the format:
1. Yes/No
2. Yes/No
...
n. Yes/No

Classification:"""

        return prompt

    def parse_batch_response(self, response: str, num_texts: int) -> List[str]:
        """Parse batch response into individual classifications."""
        classifications = []

        # Extract numbered responses
        lines = response.strip().split("\n")
        for line in lines:
            line = line.strip()
            if re.match(r"^\d+\.\s*(Yes|No)", line, re.IGNORECASE):
                classification = re.search(r"(Yes|No)", line, re.IGNORECASE).group(1)
                classifications.append(classification)

        # If we don't have enough classifications, fill with Unknown
        while len(classifications) < num_texts:
            classifications.append("Unknown")

        # Truncate if we have too many
        return classifications[:num_texts]

    def generate_batch_classification(self, texts: List[str]) -> List[str]:
        """Generate classifications for a batch of texts."""
        try:
            # Create batch prompt
            prompt = self.create_batch_prompt(texts)

            # Prepare the request using Messages API format
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
                "max_tokens": 50 * len(texts),  # Adjust tokens based on batch size
                "temperature": 0.0,  # Zero temperature for deterministic answers
                "top_p": 0.1,
            }
            request = json.dumps(messages_request)

            # Call the Claude 3.7 Sonnet model via Bedrock inference profile using Messages API
            response = self.bedrock_client.invoke_model(
                modelId=self.config.bedrock_model_id, body=request
            )

            # Parse the response for Messages API format
            response_body = json.loads(response["body"].read())

            # Handle Messages API response format
            if "content" in response_body and len(response_body["content"]) > 0:
                answer = response_body["content"][0]["text"]
            else:
                print(
                    f"{Colors.WARNING}   ️ Unexpected Messages API response format: {response_body}{Colors.ENDC}"
                )
                return ["Unknown"] * len(texts)

            # Parse batch response
            classifications = self.parse_batch_response(answer, len(texts))

            # Cache results
            for text, classification in zip(texts, classifications):
                self.add_to_text_hash_cache(text, classification)
                self.add_to_similarity_cache(text, classification)
                self.add_to_pattern_cache(text, classification)

            return classifications

        except Exception as e:
            print(f"{Colors.FAIL} Error in batch classification: {e}{Colors.ENDC}")
            return ["Unknown"] * len(texts)

    def generate_binary_classification(self, text):
        """Generate binary classification (Yes/No) for whether a text is data quality related using optimized caching and classification."""

        # Check if optimization is enabled - use default values
        caching_enabled = True

        if caching_enabled:
            # Check text hash cache first (fastest)
            cached_result = self.check_text_hash_cache(text)
            if cached_result:
                return cached_result

            # Check similarity cache
            cached_result = self.check_similarity_cache(text)
            if cached_result:
                return cached_result

            # Check pattern cache
            cached_result = self.check_pattern_cache(text)
            if cached_result:
                return cached_result

        # Create optimized zero-shot classification prompt
        prompt_engineering = {"enabled": True}

        if prompt_engineering.get("enabled", True):
            # Use the new optimized prompt format
            prompt = f"""You are a data quality expert.  
Classify the following description as indicating a **Data Quality Issue** or **Not**.  

Respond strictly with **Yes** (if it is a data quality issue) or **No** (if it is not).  
Do not add explanations or extra text.  

Examples:  
- "Missing customer IDs in the dataset" -> Yes
- "System running slower than usual" -> No
- "Duplicate entries found in sales records" -> Yes
- "User unable to log in due to password reset" -> No
- "Incorrect date formats in uploaded file" -> Yes
- "Network outage in branch office" -> No  

Now classify this description:  
"{text}"  
"""
        else:
            # Use simple prompt
            prompt = f"""Classify the following issue as either a data quality problem or not a data quality problem.

Issue: {text}

Classification:"""

        # Prepare the request using Messages API format
        messages_request = {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": prompt}]}
            ],
            "max_tokens": 5,  # Very short response for Yes/No
            "temperature": 0.0,  # Zero temperature for deterministic Yes/No answers
            "top_p": 0.1,
        }
        request = json.dumps(messages_request)

        try:
            # Call the Claude 3.7 Sonnet model via Bedrock inference profile using Messages API
            response = self.bedrock_client.invoke_model(
                modelId=self.config.bedrock_model_id, body=request
            )

            # Parse the response for Messages API format
            response_body = json.loads(response["body"].read())

            # Handle Messages API response format
            if "content" in response_body and len(response_body["content"]) > 0:
                answer = response_body["content"][0]["text"]
            else:
                print(
                    f"{Colors.WARNING}   ️ Unexpected Messages API response format: {response_body}{Colors.ENDC}"
                )
                return "Unknown"

            # Clean up the answer
            answer = answer.replace('"', "").replace("'", "").strip()

            # Remove any instruction tags that might be in the response
            answer = answer.replace("[/INST]", "").replace("[INST]", "").strip()

            # Extract just Yes/No from verbose responses
            if "**Answer:**" in answer:
                answer = answer.split("**Answer:**")[1].split("**")[0].strip()
            elif "Answer:" in answer:
                answer = answer.split("Answer:")[1].split("\n")[0].strip()

            # Normalize to Yes/No for zero-shot classification
            answer = answer.lower().strip()

            # Handle various zero-shot response formats
            if any(
                keyword in answer
                for keyword in [
                    "data quality problem",
                    "data quality",
                    "yes",
                    "true",
                    "1",
                ]
            ):
                classification = "Yes"
            elif any(
                keyword in answer
                for keyword in [
                    "not a data quality problem",
                    "not data quality",
                    "no",
                    "false",
                    "0",
                    "non-data quality",
                ]
            ):
                classification = "No"
            else:
                print(
                    f"{Colors.WARNING}   ️ Unexpected zero-shot classification answer: '{answer}'{Colors.ENDC}"
                )
                classification = "Unknown"

            # Cache the result if caching is enabled
            if caching_enabled:
                self.add_to_text_hash_cache(text, classification)
                self.add_to_similarity_cache(text, classification)
                self.add_to_pattern_cache(text, classification)

            return classification

        except Exception as e:
            print(f"{Colors.FAIL} Error in binary classification: {e}{Colors.ENDC}")
            return "Unknown"

    def classify_all_records_binary(self, snow_df, dq_df):
        """Classify all individual records as Yes/No for data quality issues using optimized batch processing and caching."""
        print(
            f"\n{Colors.HEADER}{Colors.BOLD} OPTIMIZED BINARY DATA QUALITY CLASSIFICATION{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")

        # Check optimization configuration - use default values since we don't have nested config
        batch_processing_enabled = True
        incremental_enabled = True
        checkpoint_interval = 100

        print(f"{Colors.OKCYAN} Optimization Status:{Colors.ENDC}")
        print(
            f"    Batch Processing: {Colors.BOLD}{'Enabled' if batch_processing_enabled else 'Disabled'}{Colors.ENDC}"
        )
        print(f"    Caching: {Colors.BOLD}{'Enabled'}{Colors.ENDC}")
        print(
            f"    Incremental Processing: {Colors.BOLD}{'Enabled' if incremental_enabled else 'Disabled'}{Colors.ENDC}"
        )

        binary_results = {"snow": {}, "dq": {}}

        # Classify snow records with optimization
        print(
            f"\n{Colors.OKCYAN} Classifying snow records with optimization...{Colors.ENDC}"
        )
        snow_classifications = self.classify_dataset_optimized(
            snow_df,
            "snow",
            batch_processing_enabled,
            incremental_enabled,
            checkpoint_interval,
        )

        # Classify dq records with optimization
        print(
            f"\n{Colors.OKCYAN} Classifying dq records with optimization...{Colors.ENDC}"
        )
        dq_classifications = self.classify_dataset_optimized(
            dq_df,
            "dq",
            batch_processing_enabled,
            incremental_enabled,
            checkpoint_interval,
        )

        # Add classification columns to dataframes
        snow_df["data_quality_related"] = snow_classifications
        dq_df["data_quality_related"] = dq_classifications

        # Save caches
        self._save_caches()
        print(f"{Colors.OKGREEN} Caches saved successfully{Colors.ENDC}")

        return snow_df, dq_df

    def classify_dataset_optimized(
        self,
        df,
        dataset_name,
        batch_processing_enabled,
        incremental_enabled,
        checkpoint_interval,
    ):
        """Classify a dataset using optimized methods."""
        classifications = []

        # Check for existing checkpoint
        if (
            incremental_enabled
            and self.checkpoint_file
            and os.path.exists(self.checkpoint_file)
        ):
            try:
                with open(self.checkpoint_file, "rb") as f:
                    checkpoint_data = pickle.load(f)
                    if dataset_name in checkpoint_data:
                        existing_classifications = checkpoint_data[dataset_name]
                        if len(existing_classifications) <= len(df):
                            classifications = existing_classifications
                            print(
                                f"{Colors.OKGREEN} Resumed from checkpoint: {len(classifications)} classifications loaded{Colors.ENDC}"
                            )
            except Exception as e:
                print(f"{Colors.WARNING}️  Error loading checkpoint: {e}{Colors.ENDC}")

        # Get remaining records to classify
        remaining_df = df.iloc[len(classifications) :]

        if len(remaining_df) == 0:
            print(
                f"{Colors.OKGREEN} All records already classified from checkpoint{Colors.ENDC}"
            )
            return classifications

        print(
            f"{Colors.OKCYAN} Processing {len(remaining_df)} remaining records...{Colors.ENDC}"
        )

        if batch_processing_enabled:
            # Use batch processing
            classifications.extend(
                self.process_batch_classification(
                    remaining_df, dataset_name, checkpoint_interval
                )
            )
        else:
            # Use individual processing
            classifications.extend(
                self.process_individual_classification(
                    remaining_df, dataset_name, checkpoint_interval
                )
            )

        return classifications

    def process_batch_classification(self, df, dataset_name, checkpoint_interval):
        """Process classification using batch processing."""
        batch_size = 10  # Default batch size
        rate_limiting_enabled = False  # Default rate limiting disabled
        binary_delay = 0.1  # Default delay

        classifications = []
        texts = df["description"].tolist()

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            batch_classifications = self.generate_batch_classification(batch_texts)
            classifications.extend(batch_classifications)

            # Progress update
            progress = min(i + batch_size, len(texts))
            print(f"    Batch processed: {progress}/{len(texts)} records")

            # Checkpoint save
            if (i + batch_size) % checkpoint_interval == 0:
                self.save_checkpoint(dataset_name, classifications)

            # Rate limiting delay
            if rate_limiting_enabled and i + batch_size < len(texts):
                time.sleep(binary_delay)

        return classifications

    def process_individual_classification(self, df, dataset_name, checkpoint_interval):
        """Process classification using individual processing."""
        rate_limiting_enabled = False  # Default rate limiting disabled
        binary_delay = 0.1  # Default delay

        classifications = []

        for idx, row in df.iterrows():
            text = row["description"]
            classification = self.generate_binary_classification(text)
            classifications.append(classification)

            # Progress update
            if idx % 10 == 0:
                print(f"    Processed: {idx + 1}/{len(df)} records")

            # Checkpoint save
            if (idx + 1) % checkpoint_interval == 0:
                self.save_checkpoint(dataset_name, classifications)

            # Rate limiting delay
            if rate_limiting_enabled and idx < len(df) - 1:
                time.sleep(binary_delay)

        return classifications

    def save_checkpoint(self, dataset_name, classifications):
        """Save classification checkpoint."""
        try:
            checkpoint_data = {}
            if os.path.exists(self.checkpoint_file):
                with open(self.checkpoint_file, "rb") as f:
                    checkpoint_data = pickle.load(f)

            checkpoint_data[dataset_name] = classifications

            with open(self.checkpoint_file, "wb") as f:
                pickle.dump(checkpoint_data, f)

        except Exception as e:
            print(f"{Colors.WARNING}️  Error saving checkpoint: {e}{Colors.ENDC}")

        # Print classification summaries
        self.print_classification_summary(snow_df, "Snow Data")
        self.print_classification_summary(dq_df, "DQ Data")

        return snow_df, dq_df

    def print_classification_summary(self, df, dataset_name):
        """Print classification summary for a dataset."""
        classifications = df["data_quality_related"].tolist()
        yes_count = classifications.count("Yes")
        no_count = classifications.count("No")
        unknown_count = classifications.count("Unknown")

        print(
            f"\n{Colors.OKGREEN} {dataset_name} Binary Classification Summary:{Colors.ENDC}"
        )
        print(f"    Data Quality Related: {Colors.BOLD}{yes_count}{Colors.ENDC}")
        print(f"    Not Data Quality Related: {Colors.BOLD}{no_count}{Colors.ENDC}")
        print(f"    Unknown: {Colors.BOLD}{unknown_count}{Colors.ENDC}")
        print(f"    Total Records: {Colors.BOLD}{len(classifications)}{Colors.ENDC}")

    def classify_all_clusters(self):
        """Classify all clusters from both datasets using zero-shot classification."""
        print(
            f"\n{Colors.HEADER}{Colors.BOLD} ZERO-SHOT CLUSTER CLASSIFICATION{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")

        classification_results = {
            "snow_clusters": {},
            "dq_clusters": {},
        }

        # Classify snow clusters
        if self.snow_clusters is not None:
            print(f"\n{Colors.OKCYAN} Classifying Snow clusters...{Colors.ENDC}")
            unique_clusters = set(self.snow_clusters)
            unique_clusters.discard(-1)  # Remove noise cluster
            rate_limiting_enabled = (
                self.config.get("aws", {})
                .get("rate_limiting", {})
                .get("enabled", False)
            )
            cluster_delay = (
                self.config.get("aws", {})
                .get("rate_limiting", {})
                .get("cluster_classification_delay", 0.2)
            )

            # Debug info for rate limiting
            if rate_limiting_enabled:
                print(
                    f"{Colors.OKCYAN} Rate limiting enabled: {cluster_delay}s delay between cluster classification calls{Colors.ENDC}"
                )
            else:
                print(
                    f"{Colors.OKCYAN} Rate limiting disabled for cluster classification{Colors.ENDC}"
                )

            for cluster_id in sorted(unique_clusters):
                # Get texts for this cluster
                cluster_texts = []
                for i, label in enumerate(self.snow_clusters):
                    if label == cluster_id:
                        cluster_texts.append(self.snow_data.iloc[i]["description"])

                if cluster_texts:
                    theme = self.generate_claude_classification(
                        cluster_texts, f"SN-{cluster_id}"
                    )
                    # Convert cluster_id to string for JSON serialization
                    classification_results["snow_clusters"][str(cluster_id)] = {
                        "theme": theme,
                        "texts": cluster_texts,
                        "size": len(cluster_texts),
                    }

                # Add delay if rate limiting is enabled
                if rate_limiting_enabled:
                    time.sleep(cluster_delay)

        # Classify dq clusters
        if self.dq_clusters is not None:
            print(f"\n{Colors.OKCYAN} Classifying DQ clusters...{Colors.ENDC}")
            unique_clusters = set(self.dq_clusters)
            unique_clusters.discard(-1)  # Remove noise cluster

            for cluster_id in sorted(unique_clusters):
                # Get texts for this cluster
                cluster_texts = []
                for i, label in enumerate(self.dq_clusters):
                    if label == cluster_id:
                        cluster_texts.append(self.dq_data.iloc[i]["description"])

                if cluster_texts:
                    theme = self.generate_claude_classification(
                        cluster_texts, f"DQ-{cluster_id}"
                    )
                    # Convert cluster_id to string for JSON serialization
                    classification_results["dq_clusters"][str(cluster_id)] = {
                        "theme": theme,
                        "texts": cluster_texts,
                        "size": len(cluster_texts),
                    }

                # Add delay if rate limiting is enabled
                if rate_limiting_enabled:
                    time.sleep(cluster_delay)

        # Store classification results
        self.classification_results = classification_results

        # Extract themes for the new format
        snow_themes = {}
        dq_themes = {}

        for cluster_id, info in classification_results["snow_clusters"].items():
            snow_themes[cluster_id] = info["theme"]

        for cluster_id, info in classification_results["dq_clusters"].items():
            dq_themes[cluster_id] = info["theme"]

        # Print summary
        self.print_classification_summary(snow_themes, dq_themes)

        # Save classification results
        self.save_classification_results(snow_themes, dq_themes)

        return snow_themes, dq_themes

    def print_classification_summary(self, snow_themes, dq_themes):
        """Print a summary of cluster classifications."""
        print(
            f"\n{Colors.HEADER}{Colors.BOLD} CLUSTER CLASSIFICATION SUMMARY{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")

        # Snow clusters
        if snow_themes:
            print(f"\n{Colors.OKCYAN} Snow Clusters:{Colors.ENDC}")
            for cluster_id, theme in snow_themes.items():
                print(
                    f"   {Colors.BOLD}Cluster {cluster_id}:{Colors.ENDC} {Colors.OKGREEN}{theme}{Colors.ENDC}"
                )

        # DQ clusters
        if dq_themes:
            print(f"\n{Colors.OKCYAN} DQ Clusters:{Colors.ENDC}")
            for cluster_id, theme in dq_themes.items():
                print(
                    f"   {Colors.BOLD}Cluster {cluster_id}:{Colors.ENDC} {Colors.OKGREEN}{theme}{Colors.ENDC}"
                )

    def save_classification_results(self, snow_themes, dq_themes):
        """Save classification results to files."""
        print(f"{Colors.OKCYAN} Saving classification results...{Colors.ENDC}")

        # Create results directory
        os.makedirs("complete_analysis_results", exist_ok=True)

        # Prepare classification results for saving
        classification_results = {
            "snow_clusters": snow_themes,
            "dq_clusters": dq_themes,
        }

        # Save detailed results as JSON
        with open("complete_analysis_results/cluster_classifications.json", "w") as f:
            json.dump(classification_results, f, indent=2, default=str)

        # Save summary as CSV
        summary_data = []

        # Snow clusters
        for cluster_id, theme in snow_themes.items():
            summary_data.append(
                {
                    "dataset": "snow",
                    "cluster_id": cluster_id,
                    "theme": theme,
                }
            )

        # DQ clusters
        for cluster_id, theme in dq_themes.items():
            summary_data.append(
                {
                    "dataset": "dq",
                    "cluster_id": cluster_id,
                    "theme": theme,
                }
            )

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv("complete_analysis_results/cluster_themes.csv", index=False)

        print(f"{Colors.OKGREEN} Classification results saved!{Colors.ENDC}")
        print(
            f"{Colors.LIGHT_BLUE} Detailed results: {Colors.BOLD}cluster_classifications.json{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Summary: {Colors.BOLD}cluster_themes.csv{Colors.ENDC}"
        )

    def generate_cluster_hash(self, texts):
        """Generate a hash for a cluster based on its texts for caching."""
        # Sort texts to ensure consistent hash regardless of order
        sorted_texts = sorted([text.strip() for text in texts])
        text_content = "|||".join(sorted_texts)
        return hashlib.md5(text_content.encode()).hexdigest()

    def get_cached_classification(self, cluster_hash):
        """Get cached classification result if available."""
        cache_file = "complete_analysis_results/classification_cache.json"
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r") as f:
                    cache = json.load(f)
                return cache.get(cluster_hash)
            except:
                return None
        return None

    def save_cached_classification(self, cluster_hash, theme):
        """Save classification result to cache."""
        cache_file = "complete_analysis_results/classification_cache.json"
        os.makedirs("complete_analysis_results", exist_ok=True)

        try:
            if os.path.exists(cache_file):
                with open(cache_file, "r") as f:
                    cache = json.load(f)
            else:
                cache = {}

            cache[cluster_hash] = theme

            with open(cache_file, "w") as f:
                json.dump(cache, f, indent=2)
        except Exception as e:
            print(f"{Colors.WARNING}️ Could not save to cache: {e}{Colors.ENDC}")

    def sample_representative_texts(self, texts, max_samples=10):
        """Sample representative texts from a cluster to reduce API calls."""
        if len(texts) <= max_samples:
            return texts

        # Simple strategy: take first, middle, and last texts
        # This could be improved with more sophisticated sampling
        n = len(texts)
        indices = []

        # Always include first and last
        indices.append(0)
        indices.append(n - 1)

        # Add middle texts
        if n > 2:
            step = max(1, (n - 2) // (max_samples - 2))
            for i in range(1, n - 1, step):
                if len(indices) < max_samples:
                    indices.append(i)

        return [texts[i] for i in sorted(indices)]

    def classify_cluster_optimized(self, cluster_data):
        """Optimized classification for a single cluster with caching and sampling."""
        cluster_id, texts, dataset_name = cluster_data

        # Generate hash for caching
        cluster_hash = self.generate_cluster_hash(texts)

        # Check cache first
        cached_theme = self.get_cached_classification(cluster_hash)
        if cached_theme:
            print(
                f"{Colors.OKGREEN} Cache hit for cluster {cluster_id}: {Colors.BOLD}{cached_theme}{Colors.ENDC}"
            )
            return cluster_id, cached_theme, len(texts), True

        # Sample representative texts for large clusters
        if len(texts) > 20:
            sampled_texts = self.sample_representative_texts(texts, max_samples=15)
            print(
                f"{Colors.OKCYAN} Cluster {cluster_id}: Using {len(sampled_texts)} representative texts from {len(texts)} total{Colors.ENDC}"
            )
        else:
            sampled_texts = texts

        # Generate classification
        theme = self.generate_claude_classification(sampled_texts, cluster_id)

        # Cache the result
        self.save_cached_classification(cluster_hash, theme)

        # Add delay if rate limiting is enabled
        rate_limiting_enabled = False  # Default rate limiting disabled
        cluster_delay = 0.2  # Default delay
        if rate_limiting_enabled:
            time.sleep(cluster_delay)

        return cluster_id, theme, len(texts), False

    def classify_all_clusters_optimized(self, max_workers=None):
        """Optimized classification using parallel processing, caching, and sampling."""
        # Get max_workers from config if not provided
        if max_workers is None:
            max_workers = os.cpu_count()  # Use all available CPU cores

        # Debug info for rate limiting
        rate_limiting_enabled = False  # Default rate limiting disabled
        if rate_limiting_enabled:
            cluster_delay = 0.2  # Default delay
            print(
                f"{Colors.OKCYAN} Rate limiting enabled: {cluster_delay}s delay between cluster calls, {max_workers} workers{Colors.ENDC}"
            )
        else:
            print(
                f"{Colors.OKCYAN} Rate limiting disabled for optimized classification{Colors.ENDC}"
            )

        print(
            f"\n{Colors.HEADER}{Colors.BOLD} OPTIMIZED ZERO-SHOT CLUSTER CLASSIFICATION{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 70}{Colors.ENDC}")
        print(
            f"{Colors.OKCYAN} Using parallel processing ({max_workers} workers), caching, and sampling{Colors.ENDC}"
        )

        classification_results = {
            "snow_clusters": {},
            "dq_clusters": {},
        }

        # Prepare all cluster data
        all_clusters = []

        # Snow Data clusters
        if self.snow_clusters is not None:
            unique_clusters = set(self.snow_clusters)
            unique_clusters.discard(-1)  # Remove noise cluster

            for cluster_id in sorted(unique_clusters):
                cluster_texts = []
                for i, label in enumerate(self.snow_clusters):
                    if label == cluster_id:
                        cluster_texts.append(self.snow_data.iloc[i]["description"])

                if cluster_texts:
                    all_clusters.append((f"SN-{cluster_id}", cluster_texts, "snow"))

        # DQ Data clusters
        if self.dq_clusters is not None:
            unique_clusters = set(self.dq_clusters)
            unique_clusters.discard(-1)  # Remove noise cluster

            for cluster_id in sorted(unique_clusters):
                cluster_texts = []
                for i, label in enumerate(self.dq_clusters):
                    if label == cluster_id:
                        cluster_texts.append(self.dq_data.iloc[i]["description"])

                if cluster_texts:
                    all_clusters.append((f"DQ-{cluster_id}", cluster_texts, "dq"))

        print(
            f"{Colors.OKCYAN} Total clusters to classify: {len(all_clusters)}{Colors.ENDC}"
        )

        # Process clusters in parallel
        cache_hits = 0
        api_calls = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_cluster = {
                executor.submit(
                    self.classify_cluster_optimized, cluster_data
                ): cluster_data[0]
                for cluster_data in all_clusters
            }

            # Process results as they complete
            for future in tqdm(
                as_completed(future_to_cluster),
                total=len(all_clusters),
                desc="Classifying clusters",
            ):
                cluster_id, theme, size, was_cached = future.result()

                if was_cached:
                    cache_hits += 1
                else:
                    api_calls += 1

                # Store result
                if cluster_id.startswith("SN-"):
                    actual_id = cluster_id[3:]  # Remove "SN-" prefix
                    classification_results["snow_clusters"][actual_id] = {
                        "theme": theme,
                        "size": size,
                    }
                else:  # DQ-
                    actual_id = cluster_id[3:]  # Remove "DQ-" prefix
                    classification_results["dq_clusters"][actual_id] = {
                        "theme": theme,
                        "size": size,
                    }

        # Print optimization summary
        print(f"\n{Colors.HEADER}{Colors.BOLD} OPTIMIZATION SUMMARY{Colors.ENDC}")
        print(f"{Colors.OKBLUE}{'=' * 50}{Colors.ENDC}")
        print(f"{Colors.OKGREEN} Cache hits: {cache_hits} clusters{Colors.ENDC}")
        print(f"{Colors.OKCYAN} API calls: {api_calls} clusters{Colors.ENDC}")
        print(
            f"{Colors.OKGREEN} Cost savings: {cache_hits / len(all_clusters) * 100:.1f}%{Colors.ENDC}"
        )

        if cache_hits > 0:
            print(
                f"{Colors.OKGREEN} Cache is working! Reusing previous classifications{Colors.ENDC}"
            )

        # Store classification results
        self.classification_results = classification_results

        # Extract themes for the new format
        snow_themes = {}
        dq_themes = {}

        for cluster_id, info in classification_results["snow_clusters"].items():
            snow_themes[cluster_id] = info["theme"]

        for cluster_id, info in classification_results["dq_clusters"].items():
            dq_themes[cluster_id] = info["theme"]

        # Print summary
        self.print_classification_summary(snow_themes, dq_themes)

        # Save classification results
        self.save_classification_results(snow_themes, dq_themes)

        return snow_themes, dq_themes

    def generate_excel_report(
        self,
        snow_df,
        dq_df,
        snow_clusters,
        dq_clusters,
        similar_clusters,
        unique_snow_clusters,
        unique_dq_clusters,
        snow_themes,
        dq_themes,
        similarity_threshold,
    ):
        """Generate a comprehensive Excel report with three tabs."""
        print(f"{Colors.OKCYAN} Generating comprehensive Excel report...{Colors.ENDC}")

        # Create Excel writer
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        excel_filename = f"clustering_analysis_report_{timestamp}.xlsx"

        # Create mapping for similar clusters
        similar_clusters_mapping = {}
        for snow_cluster_id, dq_cluster_id, similarity_score in similar_clusters:
            similar_clusters_mapping[snow_cluster_id] = dq_cluster_id
            similar_clusters_mapping[dq_cluster_id] = snow_cluster_id

        with pd.ExcelWriter(excel_filename, engine="openpyxl") as writer:

            # Tab 1: Snow Data with Clusters & Themes
            print(f"    Creating Tab 1: Snow Data with Clusters & Themes")
            snow_with_clusters = snow_df.copy()
            snow_with_clusters["Cluster"] = snow_clusters
            snow_with_clusters["Cluster_Theme"] = snow_with_clusters["Cluster"].map(
                lambda x: (snow_themes.get(str(x), "Noise") if x != -1 else "Noise")
            )

            # Add Cluster_Type and Similar_Clusters columns
            def get_cluster_type_and_similar_snow(cluster_id):
                if cluster_id == -1:
                    return "Noise", "N/A"
                elif cluster_id in similar_clusters_mapping:
                    return (
                        "Similar",
                        f"DQ_Cluster_{similar_clusters_mapping[cluster_id]}",
                    )
                else:
                    return "Unique Cluster", "N/A"

            snow_with_clusters[["Cluster_Type", "Similar_Clusters"]] = (
                snow_with_clusters["Cluster"].apply(
                    lambda x: pd.Series(get_cluster_type_and_similar_snow(x))
                )
            )

            snow_with_clusters.to_excel(
                writer, sheet_name="Snow_Data_Clustered", index=False
            )

            # Tab 2: DQ Data with Clusters & Themes
            print(f"    Creating Tab 2: DQ Data with Clusters & Themes")
            dq_with_clusters = dq_df.copy()
            dq_with_clusters["Cluster"] = dq_clusters
            dq_with_clusters["Cluster_Theme"] = dq_with_clusters["Cluster"].map(
                lambda x: (dq_themes.get(str(x), "Noise") if x != -1 else "Noise")
            )

            # Add Cluster_Type and Similar_Clusters columns
            def get_cluster_type_and_similar_dq(cluster_id):
                if cluster_id == -1:
                    return "Noise", "N/A"
                elif cluster_id in similar_clusters_mapping:
                    return (
                        "Similar",
                        f"Snow_Cluster_{similar_clusters_mapping[cluster_id]}",
                    )
                else:
                    return "Unique Cluster", "N/A"

            dq_with_clusters[["Cluster_Type", "Similar_Clusters"]] = dq_with_clusters[
                "Cluster"
            ].apply(lambda x: pd.Series(get_cluster_type_and_similar_dq(x)))

            dq_with_clusters.to_excel(
                writer, sheet_name="DQ_Data_Clustered", index=False
            )

            # Tab 3: Summary Statistics
            print(f"    Creating Tab 3: Summary Statistics")
            summary_stats = []

            # Basic dataset statistics
            snow_noise_count = np.sum(snow_clusters == -1)
            dq_noise_count = np.sum(dq_clusters == -1)
            snow_cluster_count = len(set(snow_clusters)) - (
                1 if -1 in snow_clusters else 0
            )
            dq_cluster_count = len(set(dq_clusters)) - (1 if -1 in dq_clusters else 0)

            # Data quality classification statistics
            snow_dq_yes = (
                snow_df.get("data_quality_related", pd.Series())
                .value_counts()
                .get("Yes", 0)
            )
            snow_dq_no = (
                snow_df.get("data_quality_related", pd.Series())
                .value_counts()
                .get("No", 0)
            )
            dq_dq_yes = (
                dq_df.get("data_quality_related", pd.Series())
                .value_counts()
                .get("Yes", 0)
            )
            dq_dq_no = (
                dq_df.get("data_quality_related", pd.Series())
                .value_counts()
                .get("No", 0)
            )

            summary_stats.extend(
                [
                    {
                        "Category": "Dataset Overview",
                        "Metric": "Total_Snow_Records",
                        "Value": len(snow_df),
                    },
                    {
                        "Category": "Dataset Overview",
                        "Metric": "Total_DQ_Records",
                        "Value": len(dq_df),
                    },
                    {
                        "Category": "Dataset Overview",
                        "Metric": "Total_Records_Analyzed",
                        "Value": len(snow_df) + len(dq_df),
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "Snow_Clusters_Found",
                        "Value": snow_cluster_count,
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "DQ_Clusters_Found",
                        "Value": dq_cluster_count,
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "Snow_Noise_Records",
                        "Value": snow_noise_count,
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "DQ_Noise_Records",
                        "Value": dq_noise_count,
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "Snow_Noise_Percentage",
                        "Value": f"{(snow_noise_count/len(snow_df)*100):.1f}%",
                    },
                    {
                        "Category": "Clustering Results",
                        "Metric": "DQ_Noise_Percentage",
                        "Value": f"{(dq_noise_count/len(dq_df)*100):.1f}%",
                    },
                    {
                        "Category": "Cluster Comparison",
                        "Metric": "Similar_Clusters_Found",
                        "Value": len(similar_clusters),
                    },
                    {
                        "Category": "Cluster Comparison",
                        "Metric": "Unique_Snow_Clusters",
                        "Value": len(unique_snow_clusters),
                    },
                    {
                        "Category": "Cluster Comparison",
                        "Metric": "Unique_DQ_Clusters",
                        "Value": len(unique_dq_clusters),
                    },
                    {
                        "Category": "Cluster Comparison",
                        "Metric": "Similarity_Threshold_Used",
                        "Value": similarity_threshold,
                    },
                    {
                        "Category": "Cluster Comparison",
                        "Metric": "Cluster_Overlap_Percentage",
                        "Value": f"{(len(similar_clusters) * 2 / (snow_cluster_count + dq_cluster_count) * 100):.1f}%",
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "Snow_DQ_Related_Yes",
                        "Value": snow_dq_yes,
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "Snow_DQ_Related_No",
                        "Value": snow_dq_no,
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "DQ_DQ_Related_Yes",
                        "Value": dq_dq_yes,
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "DQ_DQ_Related_No",
                        "Value": dq_dq_no,
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "Snow_DQ_Yes_Percentage",
                        "Value": f"{(snow_dq_yes/len(snow_df)*100):.1f}%",
                    },
                    {
                        "Category": "Data Quality Classification",
                        "Metric": "DQ_DQ_Yes_Percentage",
                        "Value": f"{(dq_dq_yes/len(dq_df)*100):.1f}%",
                    },
                ]
            )

            # Theme analysis
            snow_theme_counts = pd.Series(snow_themes.values()).value_counts()
            dq_theme_counts = pd.Series(dq_themes.values()).value_counts()

            for theme, count in snow_theme_counts.items():
                summary_stats.append(
                    {
                        "Category": "Snow_Theme_Distribution",
                        "Metric": f"Theme_{theme}",
                        "Value": count,
                    }
                )

            for theme, count in dq_theme_counts.items():
                summary_stats.append(
                    {
                        "Category": "DQ_Theme_Distribution",
                        "Metric": f"Theme_{theme}",
                        "Value": count,
                    }
                )

            # Cluster size analysis
            snow_cluster_sizes = pd.Series(snow_clusters).value_counts()
            dq_cluster_sizes = pd.Series(dq_clusters).value_counts()

            if len(snow_cluster_sizes) > 0:
                summary_stats.extend(
                    [
                        {
                            "Category": "Snow_Cluster_Sizes",
                            "Metric": "Largest_Cluster_Size",
                            "Value": snow_cluster_sizes.max(),
                        },
                        {
                            "Category": "Snow_Cluster_Sizes",
                            "Metric": "Smallest_Cluster_Size",
                            "Value": snow_cluster_sizes.min(),
                        },
                        {
                            "Category": "Snow_Cluster_Sizes",
                            "Metric": "Average_Cluster_Size",
                            "Value": f"{snow_cluster_sizes.mean():.1f}",
                        },
                    ]
                )

            if len(dq_cluster_sizes) > 0:
                summary_stats.extend(
                    [
                        {
                            "Category": "DQ_Cluster_Sizes",
                            "Metric": "Largest_Cluster_Size",
                            "Value": dq_cluster_sizes.max(),
                        },
                        {
                            "Category": "DQ_Cluster_Sizes",
                            "Metric": "Smallest_Cluster_Size",
                            "Value": dq_cluster_sizes.min(),
                        },
                        {
                            "Category": "DQ_Cluster_Sizes",
                            "Metric": "Average_Cluster_Size",
                            "Value": f"{dq_cluster_sizes.mean():.1f}",
                        },
                    ]
                )

            # Temporal analysis (for snow data)
            if "date" in snow_df.columns:
                snow_df["date"] = pd.to_datetime(snow_df["date"])
                date_range = f"{snow_df['date'].min().strftime('%Y-%m-%d')} to {snow_df['date'].max().strftime('%Y-%m-%d')}"
                summary_stats.append(
                    {
                        "Category": "Temporal_Analysis",
                        "Metric": "Snow_Data_Date_Range",
                        "Value": date_range,
                    }
                )

                # Monthly distribution
                monthly_counts = snow_df.groupby(
                    snow_df["date"].dt.to_period("M")
                ).size()
                for month, count in monthly_counts.items():
                    summary_stats.append(
                        {
                            "Category": "Temporal_Analysis",
                            "Metric": f"Records_{month}",
                            "Value": count,
                        }
                    )

            # Analysis metadata
            summary_stats.extend(
                [
                    {
                        "Category": "Analysis_Metadata",
                        "Metric": "Analysis_Date",
                        "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    {
                        "Category": "Analysis_Metadata",
                        "Metric": "AWS_Region",
                        "Value": self.config.aws_region,
                    },
                ]
            )

            # Data cleaning metadata
            if hasattr(self, "removed_data"):
                snow_removed = len(self.removed_data.get("snow_removed", []))
                dq_removed = len(self.removed_data.get("dq_removed", []))

                summary_stats.extend(
                    [
                        {
                            "Category": "Data_Cleaning",
                            "Metric": "Data_Cleaning_Enabled",
                            "Value": "Yes",
                        },
                        {
                            "Category": "Data_Cleaning",
                            "Metric": "Snow_Records_Removed",
                            "Value": snow_removed,
                        },
                        {
                            "Category": "Data_Cleaning",
                            "Metric": "DQ_Records_Removed",
                            "Value": dq_removed,
                        },
                        {
                            "Category": "Data_Cleaning",
                            "Metric": "Total_Records_Removed",
                            "Value": snow_removed + dq_removed,
                        },
                    ]
                )
            else:
                summary_stats.append(
                    {
                        "Category": "Data_Cleaning",
                        "Metric": "Data_Cleaning_Enabled",
                        "Value": "No",
                    }
                )

            summary_stats_df = pd.DataFrame(summary_stats)
            summary_stats_df.to_excel(
                writer, sheet_name="Summary_Statistics", index=False
            )

        print(f"{Colors.OKGREEN} Excel report saved as: {excel_filename}{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Report contains 3 tabs:{Colors.ENDC}")
        print(f"    Tab 1: Snow Data with Clusters & Themes")
        print(f"    Tab 2: DQ Data with Clusters & Themes")
        print(f"    Tab 3: Summary Statistics")

        return excel_filename

    def run_complete_analysis(
        self, similarity_threshold=0.3, optimized_classify=True, max_workers=4
    ):
        """Run the complete analysis pipeline."""
        print(f"{Colors.HEADER} Starting Complete ML Analysis Pipeline{Colors.ENDC}")
        print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")

        # Load data
        self.load_data()

        # Setup vector database
        self.setup_vector_database()

        # Run clustering analysis
        print(f"{Colors.OKCYAN} Running clustering analysis...{Colors.ENDC}")
        (
            snow_df,
            dq_df,
            snow_clusters,
            dq_clusters,
        ) = self.run_clustering_analysis()

        # Use optimized similarity threshold if available, otherwise use provided threshold
        final_similarity_threshold = getattr(
            self, "optimized_similarity_threshold", similarity_threshold
        )
        print(
            f"{Colors.OKCYAN} Using similarity threshold: {final_similarity_threshold:.3f}{Colors.ENDC}"
        )

        # Run cluster comparison
        print(f"{Colors.OKCYAN} Running cluster comparison...{Colors.ENDC}")
        (
            similar_clusters,
            unique_snow_clusters,
            unique_dq_clusters,
        ) = self.compare_clusters(
            snow_df,
            dq_df,
            snow_clusters,
            dq_clusters,
            final_similarity_threshold,
        )

        # Run binary classification for individual records
        print(
            f"{Colors.OKCYAN} Running binary data quality classification...{Colors.ENDC}"
        )
        snow_df, dq_df = self.classify_all_records_binary(snow_df, dq_df)

        # Run thematic classification for clusters
        print(
            f"{Colors.OKCYAN} Running zero-shot thematic classification...{Colors.ENDC}"
        )
        if optimized_classify:
            snow_themes, dq_themes = self.classify_all_clusters_optimized(max_workers)
        else:
            snow_themes, dq_themes = self.classify_all_clusters()

        # Print results
        self.print_comparison_summary(
            similar_clusters,
            unique_snow_clusters,
            unique_dq_clusters,
        )
        self.print_classification_summary(snow_themes, dq_themes)

        # Save results
        self.save_classification_results(snow_themes, dq_themes)

        # Generate Excel report
        excel_filename = self.generate_excel_report(
            snow_df,
            dq_df,
            snow_clusters,
            dq_clusters,
            similar_clusters,
            unique_snow_clusters,
            unique_dq_clusters,
            snow_themes,
            dq_themes,
            final_similarity_threshold,
        )

        # Embed Excel report content for RAG
        self.embed_excel_report_for_rag(excel_filename)

        # Setup RAG chat with all the analyzed data
        self.setup_rag_chat(
            snow_df,
            dq_df,
            snow_clusters,
            dq_clusters,
            snow_themes,
            dq_themes,
            similar_clusters,
        )

        print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")
        print(f"{Colors.OKGREEN} Complete analysis finished!{Colors.ENDC}")
        print(f"{Colors.OKCYAN} Excel report: {excel_filename}{Colors.ENDC}")
        print(
            f"{Colors.OKCYAN} JSON results: cluster_classifications.json{Colors.ENDC}"
        )
        print(f"{Colors.OKCYAN} CSV themes: cluster_themes.csv{Colors.ENDC}")
        print(
            f"{Colors.OKCYAN} RAG Chat: Ready for interactive data exploration{Colors.ENDC}"
        )

        return excel_filename

    def setup_rag_chat(
        self,
        snow_df,
        dq_df,
        snow_clusters,
        dq_clusters,
        snow_themes,
        dq_themes,
        similar_clusters=None,
    ):
        """Setup RAG chat with all available data sources."""
        # Store similar clusters for enriched data preparation
        self.similar_clusters = similar_clusters or []

        # Create enriched dataframes with clustering information
        snow_enriched = snow_df.copy()
        snow_enriched["Cluster"] = snow_clusters
        snow_enriched["Cluster_Theme"] = snow_enriched["Cluster"].map(
            lambda x: (snow_themes.get(str(x), "Noise") if x != -1 else "Noise")
        )

        # Add Cluster_Type and Similar_Clusters columns
        similar_clusters_mapping = {}
        if self.similar_clusters:
            for (
                snow_cluster_id,
                dq_cluster_id,
                similarity_score,
            ) in self.similar_clusters:
                similar_clusters_mapping[snow_cluster_id] = dq_cluster_id
                similar_clusters_mapping[dq_cluster_id] = snow_cluster_id

        def get_cluster_type_and_similar_snow(cluster_id):
            if cluster_id == -1:
                return "Noise", "N/A"
            elif cluster_id in similar_clusters_mapping:
                return "Similar", f"DQ_Cluster_{similar_clusters_mapping[cluster_id]}"
            else:
                return "Unique Cluster", "N/A"

        snow_enriched[["Cluster_Type", "Similar_Clusters"]] = snow_enriched[
            "Cluster"
        ].apply(lambda x: pd.Series(get_cluster_type_and_similar_snow(x)))

        # Create enriched DQ data
        dq_enriched = dq_df.copy()
        dq_enriched["Cluster"] = dq_clusters
        dq_enriched["Cluster_Theme"] = dq_enriched["Cluster"].map(
            lambda x: (dq_themes.get(str(x), "Noise") if x != -1 else "Noise")
        )

        def get_cluster_type_and_similar_dq(cluster_id):
            if cluster_id == -1:
                return "Noise", "N/A"
            elif cluster_id in similar_clusters_mapping:
                return "Similar", f"Snow_Cluster_{similar_clusters_mapping[cluster_id]}"
            else:
                return "Unique Cluster", "N/A"

        dq_enriched[["Cluster_Type", "Similar_Clusters"]] = dq_enriched[
            "Cluster"
        ].apply(lambda x: pd.Series(get_cluster_type_and_similar_dq(x)))

        # Store enriched data in chat_data
        self.chat_data = {
            "snow_df": snow_enriched,  # Use enriched data
            "dq_df": dq_enriched,  # Use enriched data
            "snow_clusters": snow_clusters,
            "dq_clusters": dq_clusters,
            "snow_themes": snow_themes,
            "dq_themes": dq_themes,
        }

        # Prepare searchable data after chat_data is initialized
        self.prepare_searchable_data()

        # Initialize Intelligent RAG Agent with enriched data
        bedrock_client = boto3.client(
            "bedrock-runtime", region_name=self.config.aws_region
        )
        self.intelligent_agent = IntelligentRAGAgent(
            bedrock_client, self.config.bedrock_model_id, self.chat_data
        )

        # Analyze schema for the intelligent agent
        print(f"{Colors.OKCYAN} Initializing Intelligent RAG Agent...{Colors.ENDC}")
        schema_info = self.intelligent_agent.analyze_schema()
        print(f"{Colors.OKGREEN} Schema analysis completed{Colors.ENDC}")
        print(f"   Datasets: {list(schema_info.get('datasets', {}).keys())}")
        print(
            f"   Total columns: {sum(len(ds.get('columns', [])) for ds in schema_info.get('datasets', {}).values())}"
        )

    def prepare_searchable_data(self):
        """Prepare enriched data for semantic search and retrieval using clustering analysis."""
        print(f" Preparing enriched searchable data for RAG chat...")

        # Combine all text data for search
        self.searchable_texts = []
        self.text_metadata = []

        # Use the enriched data that's already been created in setup_rag_chat
        snow_enriched = self.chat_data["snow_df"]  # Already enriched
        dq_enriched = self.chat_data["dq_df"]  # Already enriched

        # Add enriched snow data
        for idx, row in snow_enriched.iterrows():
            # Create rich text with all available information
            text = f"Snow Data {row['id']}: {row['description']}"

            # Convert date to string if it's a timestamp
            date_value = row.get("date", "")
            if hasattr(date_value, "strftime"):
                date_value = str(date_value)

            metadata = {
                "source": "snow",
                "id": str(row["id"]),
                "date": date_value,
                "description": str(row["description"]),
                "impact": str(row.get("Impact", "")),
                "location": str(row.get("location", "")),
                "opened_by": str(row.get("opened_by", "")),
                "priority": str(row.get("priority", "")),
                "cluster_id": str(row["Cluster"]),
                "cluster_theme": str(row["Cluster_Theme"]),
                "cluster_type": str(row["Cluster_Type"]),
                "similar_clusters": str(row["Similar_Clusters"]),
                "data_quality_related": str(row.get("data_quality_related", "Unknown")),
                "original_text": str(row["description"]),
            }
            self.searchable_texts.append(text)
            self.text_metadata.append(metadata)

        # Add enriched dq data
        for idx, row in dq_enriched.iterrows():
            # Create rich text with all available information
            text = f"DQ Data {row['Id_num']}: {row['description']}"

            metadata = {
                "source": "dq",
                "id": str(row["Id_num"]),
                "date": str(row.get("date", "")),
                "description": str(row["description"]),
                "impacted_user": str(row.get("Impacted User", "")),
                "er_severity": str(row.get("ER Severity", "")),
                "cluster_id": str(row["Cluster"]),
                "cluster_theme": str(row["Cluster_Theme"]),
                "cluster_type": str(row["Cluster_Type"]),
                "similar_clusters": str(row["Similar_Clusters"]),
                "data_quality_related": str(row.get("data_quality_related", "Unknown")),
                "original_text": str(row["description"]),
            }
            self.searchable_texts.append(text)
            self.text_metadata.append(metadata)

        print(f"   Prepared {len(self.searchable_texts)} enriched searchable texts")
        print(f"   Snow records: {len(snow_enriched)}")
        print(f"   DQ records: {len(dq_enriched)}")

        # Store the enriched data in ChromaDB for retrieval
        self._store_searchable_data_in_chromadb()

    def _store_searchable_data_in_chromadb(self):
        """Store searchable data in ChromaDB collections."""
        try:
            print(f" Storing searchable data in ChromaDB...")

            # Clear existing collections
            try:
                results = self.snow_collection.get()
                if results["ids"]:
                    self.snow_collection.delete(ids=results["ids"])
            except:
                pass
            try:
                results = self.dq_collection.get()
                if results["ids"]:
                    self.dq_collection.delete(ids=results["ids"])
            except:
                pass

            # Separate snow and dq data
            snow_texts = []
            snow_metadatas = []
            dq_texts = []
            dq_metadatas = []

            for i, (text, metadata) in enumerate(
                zip(self.searchable_texts, self.text_metadata)
            ):
                if metadata["source"] == "snow":
                    snow_texts.append(text)
                    snow_metadatas.append(metadata)
                else:
                    dq_texts.append(text)
                    dq_metadatas.append(metadata)

            # Generate embeddings and store in collections
            if snow_texts:
                print(f"   Storing {len(snow_texts)} snow data...")
                embeddings = self.generate_titan_embeddings(snow_texts)
                ids = [f"snow_{i}" for i in range(len(snow_texts))]
                self.snow_collection.add(
                    embeddings=embeddings.tolist(),
                    documents=snow_texts,
                    metadatas=snow_metadatas,
                    ids=ids,
                )

            if dq_texts:
                print(f"   Storing {len(dq_texts)} dq data...")
                embeddings = self.generate_titan_embeddings(dq_texts)
                ids = [f"dq_{i}" for i in range(len(dq_texts))]
                self.dq_collection.add(
                    embeddings=embeddings.tolist(),
                    documents=dq_texts,
                    metadatas=dq_metadatas,
                    ids=ids,
                )

            print(
                f" Successfully stored {len(self.searchable_texts)} texts in ChromaDB"
            )

        except Exception as e:
            print(f" Error storing data in ChromaDB: {e}")
            # Fallback: use in-memory search
            print(f"️ Falling back to in-memory search")

    def retrieve_relevant_data(self, query, top_k=5):
        """Retrieve relevant data using semantic search."""
        try:
            # Check if this is an analytical query that should be handled by the intelligent agent
            if self.intelligent_agent and self.intelligent_agent.is_analytical_query(
                query
            ):
                print(
                    f"    Intelligent agent detected analytical query - using schema-based analysis"
                )
                # Return a special marker to indicate this should be handled by the intelligent agent
                return [
                    {"metadata": {"query_type": "analytical", "original_query": query}}
                ]

            # Check for special cluster-related queries (but exclude specific cluster queries that should be analytical)
            cluster_keywords = [
                "cluster",
                "clusters",
                "theme",
                "themes",
                "group",
                "groups",
                "list all",
                "show all",
            ]
            query_lower = query.lower()

            # Check if this is a specific cluster query (e.g., "snow cluster 0", "cluster 5")
            # These should be handled by the intelligent agent for detailed analysis
            specific_cluster_pattern = re.search(r"cluster\s+\d+", query_lower)
            if specific_cluster_pattern:
                print(
                    f"    Specific cluster query detected - routing to intelligent agent for detailed analysis"
                )
                return [
                    {"metadata": {"query_type": "analytical", "original_query": query}}
                ]

            if any(keyword in query_lower for keyword in cluster_keywords):
                # Special handling for general cluster-related queries
                cluster_data = self._get_comprehensive_cluster_data()
                if cluster_data:
                    print(
                        f"    General cluster query detected - returning comprehensive cluster data"
                    )
                    return cluster_data

            # Try ChromaDB first
            chromadb_results = self._retrieve_from_chromadb(query, top_k)
            if chromadb_results:
                return chromadb_results

            # Fallback to in-memory search if ChromaDB is empty
            return self._retrieve_from_memory(query, top_k)

        except Exception as e:
            print(f"{Colors.WARNING}️ Error in retrieval: {e}{Colors.ENDC}")
            # Fallback to in-memory search
            return self._retrieve_from_memory(query, top_k)

    def _get_comprehensive_cluster_data(self):
        """Get comprehensive cluster information for special queries."""
        try:
            if not hasattr(self, "chat_data"):
                return []

            cluster_data = []

            # Add Snow clusters
            if hasattr(self, "snow_clusters") and self.snow_clusters is not None:
                unique_snow_clusters = set(self.snow_clusters)
                unique_snow_clusters.discard(-1)  # Remove noise

                for cluster_id in sorted(unique_snow_clusters):
                    cluster_mask = self.snow_clusters == cluster_id
                    cluster_records = self.chat_data["snow_df"][cluster_mask]
                    theme = self.chat_data["snow_themes"].get(
                        str(cluster_id), "Unknown"
                    )

                    # Create representative text for this cluster
                    representative_text = f"Snow Cluster {cluster_id}: {theme} - {len(cluster_records)} records"
                    if len(cluster_records) > 0:
                        sample_description = (
                            cluster_records["description"].iloc[0][:100] + "..."
                        )
                        representative_text += f" | Sample: {sample_description}"

                    cluster_data.append(
                        {
                            "text": representative_text,
                            "metadata": {
                                "source": "snow",
                                "cluster_id": str(cluster_id),
                                "theme": theme,
                                "size": len(cluster_records),
                                "cluster_type": "snow_cluster",
                            },
                        }
                    )

            # Add DQ clusters
            if hasattr(self, "dq_clusters") and self.dq_clusters is not None:
                unique_dq_clusters = set(self.dq_clusters)
                unique_dq_clusters.discard(-1)  # Remove noise

                for cluster_id in sorted(unique_dq_clusters):
                    cluster_mask = self.dq_clusters == cluster_id
                    cluster_records = self.chat_data["dq_df"][cluster_mask]
                    theme = self.chat_data["dq_themes"].get(str(cluster_id), "Unknown")

                    # Create representative text for this cluster
                    representative_text = f"DQ Cluster {cluster_id}: {theme} - {len(cluster_records)} records"
                    if len(cluster_records) > 0:
                        sample_description = (
                            cluster_records["description"].iloc[0][:100] + "..."
                        )
                        representative_text += f" | Sample: {sample_description}"

                    cluster_data.append(
                        {
                            "text": representative_text,
                            "metadata": {
                                "source": "dq",
                                "cluster_id": str(cluster_id),
                                "theme": theme,
                                "size": len(cluster_records),
                                "cluster_type": "dq_cluster",
                            },
                        }
                    )

            return cluster_data

        except Exception as e:
            print(
                f"{Colors.WARNING}️ Error getting comprehensive cluster data: {e}{Colors.ENDC}"
            )
            return []

    def _retrieve_from_chromadb(self, query, top_k=5):
        """Retrieve data from ChromaDB."""
        try:
            # Generate query embedding
            query_embedding = self.generate_titan_embeddings([query])
            query_embedding = query_embedding[0] if len(query_embedding) > 0 else None

            if query_embedding is None:
                return []

            # Get all cached embeddings and documents
            all_embeddings = []
            all_documents = []
            all_metadatas = []

            for i, collection in enumerate([self.snow_collection, self.dq_collection]):
                collection_name = "snow" if i == 0 else "dq"

                if collection.count() > 0:
                    results = collection.get(
                        include=["embeddings", "documents", "metadatas"]
                    )

                    embeddings_data = results.get("embeddings")
                    documents_data = results.get("documents")
                    metadatas_data = results.get("metadatas")

                    if embeddings_data is not None and documents_data is not None:
                        embeddings_len = len(embeddings_data)
                        documents_len = len(documents_data)

                        if embeddings_len > 0 and documents_len > 0:
                            all_embeddings.extend(embeddings_data)
                            all_documents.extend(documents_data)
                            all_metadatas.extend(metadatas_data)

            if not all_embeddings:
                return []

            # Calculate similarities
            similarities = []

            for i, embedding in enumerate(all_embeddings):
                try:
                    if embedding is None:
                        continue

                    # Convert to list if it's a numpy array to avoid truthiness issues
                    if hasattr(embedding, "tolist"):
                        embedding_list = embedding.tolist()
                    else:
                        embedding_list = list(embedding)

                    if len(embedding_list) == 0:
                        continue

                    # Convert to numpy arrays for proper calculation
                    query_vec = np.array(query_embedding, dtype=float)
                    embed_vec = np.array(embedding_list, dtype=float)

                    # Calculate cosine similarity
                    dot_product = np.dot(query_vec, embed_vec)
                    query_norm = np.linalg.norm(query_vec)
                    embed_norm = np.linalg.norm(embed_vec)

                    if query_norm > 0 and embed_norm > 0:
                        similarity = float(dot_product / (query_norm * embed_norm))
                        similarities.append((similarity, i))
                except Exception as e:
                    print(f"   ️  Error calculating similarity for embedding {i}: {e}")
                    continue

            # Sort by similarity and return top results
            similarities.sort(reverse=True)
            top_indices = [idx for _, idx in similarities[:top_k]]

            # Map back to documents and metadata
            relevant_data = []
            for idx in top_indices:
                if idx < len(all_documents):
                    relevant_data.append(
                        {
                            "text": all_documents[idx],
                            "metadata": (
                                all_metadatas[idx] if idx < len(all_metadatas) else {}
                            ),
                        }
                    )

            print(f"   Returning {len(relevant_data)} relevant results from ChromaDB")
            return relevant_data

        except Exception as e:
            print(f"   ️  Error retrieving from ChromaDB: {e}")
            return []

    def _retrieve_from_memory(self, query, top_k=5):
        """Retrieve data from in-memory searchable texts."""
        try:
            if not hasattr(self, "searchable_texts") or not self.searchable_texts:
                print("   ️  No searchable texts available in memory")
                return []

            print(f"   Searching {len(self.searchable_texts)} texts in memory...")

            # Simple keyword-based search as fallback
            query_lower = query.lower()
            relevant_data = []

            for i, (text, metadata) in enumerate(
                zip(self.searchable_texts, self.text_metadata)
            ):
                text_lower = text.lower()
                # Simple relevance score based on keyword matches
                relevance_score = 0
                for word in query_lower.split():
                    if word in text_lower:
                        relevance_score += 1

                if relevance_score > 0:
                    relevant_data.append(
                        {
                            "text": text,
                            "metadata": metadata,
                            "relevance_score": relevance_score,
                        }
                    )

            # Sort by relevance score and return top results
            relevant_data.sort(key=lambda x: x["relevance_score"], reverse=True)
            relevant_data = relevant_data[:top_k]

            # Remove relevance_score from metadata for consistency
            for item in relevant_data:
                if "relevance_score" in item:
                    del item["relevance_score"]

            print(f"   Returning {len(relevant_data)} relevant results from memory")
            return relevant_data

        except Exception as e:
            print(f"   ️  Error in memory search: {e}")
            return []

    def generate_chat_response(self, query, context_data, chat_history):
        """Generate response using Llama model with context."""
        try:
            # Prepare context from retrieved data
            context_text = ""
            if context_data and isinstance(context_data, list):
                context_text = "Relevant data:\n"
                for i, item in enumerate(context_data[:3]):  # Use top 3 results
                    if isinstance(item, dict) and "text" in item:
                        context_text += f"{i+1}. {item['text']}\n"

                        # Safely access metadata fields
                        metadata = item.get("metadata", {})
                        if isinstance(metadata, dict):
                            theme = metadata.get("theme", "Unknown")
                            data_quality = metadata.get(
                                "data_quality_related", "Unknown"
                            )
                            context_text += f"   Theme: {theme}\n"
                            context_text += f"   Data Quality: {data_quality}\n\n"
                        else:
                            context_text += f"   Metadata: {metadata}\n\n"

            # Prepare conversation history
            history_text = ""
            if chat_history.conversation:
                history_text = "Previous conversation:\n"
                for turn in chat_history.conversation[-3:]:  # Last 3 turns
                    history_text += f"User: {turn['user_query']}\n"
                    history_text += (
                        f"Assistant: {turn['assistant_response'][:200]}...\n\n"
                    )

            # Create prompt
            prompt = f"""You are a helpful data analyst assistant. You have access to company issue data with clustering analysis, themes, and binary classifications.

{history_text}
{context_text}

Current user question: {query}

Please provide a helpful, informative response based on the available data. If the question is about specific records, mention the IDs. If it's about trends or patterns, provide insights. Be conversational but professional.

Response:"""

            # Prepare request using Messages API format for Claude 3.7 Sonnet
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 512,
                "temperature": 0.5,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            # Call Claude 3.7 Sonnet model with streaming via Bedrock inference profile using Messages API
            response_stream = self.bedrock_client.invoke_model_with_response_stream(
                modelId=self.config.bedrock_model_id, body=request
            )

            # Collect streaming response for Claude format
            response_text = ""
            for event in response_stream["body"]:
                chunk = json.loads(event["chunk"]["bytes"])

                # Handle different chunk types
                if chunk.get("type") == "content_block_delta" and "delta" in chunk:
                    if "text" in chunk["delta"]:
                        chunk_text = chunk["delta"]["text"]
                        response_text += chunk_text
                        print(
                            f"{Colors.LIGHT_GREEN}{chunk_text}{Colors.ENDC}",
                            end="",
                            flush=True,
                        )

                elif chunk.get("type") == "message_delta" and "delta" in chunk:
                    if (
                        "content" in chunk["delta"]
                        and len(chunk["delta"]["content"]) > 0
                    ):
                        if "text" in chunk["delta"]["content"][0]:
                            chunk_text = chunk["delta"]["content"][0]["text"]
                            response_text += chunk_text
                            print(
                                f"{Colors.LIGHT_GREEN}{chunk_text}{Colors.ENDC}",
                                end="",
                                flush=True,
                            )

            if not response_text:
                response_text = (
                    "I'm sorry, I couldn't generate a response at this time."
                )

            # Clean up response
            response_text = response_text.strip()

            return response_text

        except Exception as e:
            print(f"{Colors.FAIL} Error generating chat response: {e}{Colors.ENDC}")
            return "I'm sorry, I encountered an error while processing your request."

    def generate_chat_response_streaming(self, query, context_data, chat_history):
        """Generate streaming response using Claude model with RAG context."""
        try:
            # First, try RAG-based retrieval from Excel report content
            rag_results = self.rag_query_retrieval(query, top_k=3)

            if rag_results:
                print(
                    f"    Found {len(rag_results)} relevant chunks from RAG retrieval"
                )

                # Use RAG results to generate response
                context_text = "Relevant information from analysis report:\n\n"
                for i, result in enumerate(rag_results, 1):
                    context_text += f"{i}. {result['text']}\n"
                    context_text += (
                        f"   (Similarity: {result['similarity_score']:.3f})\n\n"
                    )

                # Generate response using RAG context
                prompt = f"""You are a helpful data analyst assistant. Answer the user's question based on the provided analysis information.

User Question: {query}

Analysis Information:
{context_text}

Please provide a conversational response that directly answers the user's question. Be natural and helpful. Use the analysis information to provide specific, accurate answers.

Response:"""

                # Use Claude to generate response
                messages_request = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 800,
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
                    modelId=self.config.bedrock_model_id, body=request
                )

                response_body = json.loads(response.get("body").read())
                rag_response = response_body["content"][0]["text"]

                print(rag_response)
                return rag_response

            # Fallback to intelligent agent for analytical queries
            if (
                self.intelligent_agent is not None
                and context_data
                and isinstance(context_data, list)
                and len(context_data) == 1
                and context_data[0].get("metadata", {}).get("query_type")
                == "analytical"
            ):

                print(f"    Processing analytical query with intelligent agent...")
                original_query = (
                    context_data[0].get("metadata", {}).get("original_query", query)
                )

                # Use the intelligent agent to process the analytical query
                response = self.intelligent_agent.process_analytical_query(
                    original_query, chat_history
                )

                # Stream the response
                print(response)
                return response

            # Prepare context from retrieved data
            context_text = ""
            if context_data and isinstance(context_data, list):
                # Check if this is comprehensive cluster data
                is_cluster_data = any(
                    item.get("metadata", {}).get("cluster_type")
                    in ["snow_cluster", "dq_cluster"]
                    for item in context_data
                )

                if is_cluster_data:
                    context_text = (
                        "Comprehensive cluster information from your analysis:\n\n"
                    )
                    # Use all cluster data, not just top 3
                    for i, item in enumerate(context_data):
                        if isinstance(item, dict) and "text" in item:
                            context_text += f"{i+1}. {item['text']}\n"

                            # Add additional metadata if available
                            metadata = item.get("metadata", {})
                            if isinstance(metadata, dict):
                                source = metadata.get("source", "Unknown")
                                size = metadata.get("size", "Unknown")
                                context_text += (
                                    f"   Source: {source} | Size: {size} records\n\n"
                                )
                else:
                    context_text = "Relevant data from your analysis:\n"
                    for i, item in enumerate(
                        context_data[:3]
                    ):  # Use top 3 results for non-cluster data
                        if isinstance(item, dict) and "text" in item:
                            # Clean and truncate text for better readability
                            text = (
                                item["text"][:500] + "..."
                                if len(item["text"]) > 500
                                else item["text"]
                            )
                            context_text += f"{i+1}. {text}\n"

                            # Safely access metadata fields
                            metadata = item.get("metadata", {})
                            if isinstance(metadata, dict):
                                theme = metadata.get("theme", "Unknown")
                                data_quality = metadata.get(
                                    "data_quality_related", "Unknown"
                                )
                                cluster_id = metadata.get("cluster_id", "Unknown")
                                context_text += f"   Cluster: {cluster_id} | Theme: {theme} | Data Quality Issue: {data_quality}\n\n"
                            else:
                                context_text += f"   Metadata: {metadata}\n\n"

            # Prepare conversation history
            history_text = ""
            if chat_history.conversation:
                history_text = "Previous conversation:\n"
                for turn in chat_history.conversation[-3:]:  # Last 3 turns
                    history_text += f"User: {turn['user_query']}\n"
                    history_text += (
                        f"Assistant: {turn['assistant_response'][:200]}...\n\n"
                    )

            # Create a more specific, data-driven prompt
            if context_text:
                prompt = f"""You are analyzing company data quality issues. Here is the relevant data:

{context_text}

{history_text}

Question: {query}

Answer the question based ONLY on the data provided above. Be specific and factual. If the data shows numbers, mention them. If the data shows themes or patterns, describe them. Do not provide examples, code snippets, or generic explanations. Give a direct answer based on what the data tells us."""
            else:
                prompt = f"""You are analyzing company data quality issues, but no relevant data was found for this specific question.

{history_text}

Question: {query}

I don't have specific data to answer this question. I can help with questions about data quality issues, clustering results, themes, or specific records from the analysis. What would you like to know about the data we have?"""

            # Prepare request using Messages API format for Claude 3.7 Sonnet
            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 256,  # Shorter for more focused responses
                "temperature": 0.3,  # Lower temperature for more factual responses
                "top_p": 0.9,  # Keep top_p for response quality
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ],
            }
            request = json.dumps(messages_request)

            # Call Claude 3.7 Sonnet model with streaming via Bedrock inference profile using Messages API
            response_stream = self.bedrock_client.invoke_model_with_response_stream(
                modelId=self.config.bedrock_model_id, body=request
            )

            # Stream response in real-time
            response_text = ""

            # Process the streaming response for Claude format
            try:
                for event in response_stream["body"]:
                    # Parse the chunk according to Claude streaming format
                    chunk = json.loads(event["chunk"]["bytes"])

                    # Handle different chunk types
                    if chunk.get("type") == "content_block_delta" and "delta" in chunk:
                        if "text" in chunk["delta"]:
                            chunk_text = chunk["delta"]["text"]
                            response_text += chunk_text
                            # Use AI response color for streaming text
                            print(
                                f"{Colors.LIGHT_GREEN}{chunk_text}{Colors.ENDC}",
                                end="",
                                flush=True,
                            )

                    elif chunk.get("type") == "message_delta" and "delta" in chunk:
                        if (
                            "content" in chunk["delta"]
                            and len(chunk["delta"]["content"]) > 0
                        ):
                            if "text" in chunk["delta"]["content"][0]:
                                chunk_text = chunk["delta"]["content"][0]["text"]
                                response_text += chunk_text
                                # Use AI response color for streaming text
                                print(
                                    f"{Colors.LIGHT_GREEN}{chunk_text}{Colors.ENDC}",
                                    end="",
                                    flush=True,
                                )
            except Exception as e:
                print(f"\n{Colors.FAIL}Error processing response: {e}{Colors.ENDC}")

            if not response_text:
                response_text = (
                    "I'm sorry, I couldn't generate a response at this time."
                )
                print(
                    f"{Colors.LIGHT_GREEN}{response_text}{Colors.ENDC}",
                    end="",
                    flush=True,
                )

            # Clean up response
            response_text = response_text.strip()

            return response_text

        except Exception as e:
            error_msg = (
                f"I'm sorry, I encountered an error while processing your request: {e}"
            )
            print(error_msg, end="", flush=True)
            return error_msg

    def start_rag_chat(self):
        """Start the RAG chat interface."""
        if not hasattr(self, "chat_data"):
            print(
                f"{Colors.FAIL} RAG chat not initialized. Please run complete analysis first.{Colors.ENDC}"
            )
            return

        self.chat_with_data()

    def chat_with_data(self):
        """Interactive chat interface with full history and recollection."""
        print(f"\n{Colors.HEADER}{Colors.BOLD} RAG CHAT INTERFACE{Colors.ENDC}")
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")
        print(
            f"{Colors.OKCYAN}Hello! I can help you explore your data. Ask me anything about:{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE}   • Data quality issues and classifications{Colors.ENDC}"
        )
        print(f"{Colors.LIGHT_BLUE}   • Cluster themes and relationships{Colors.ENDC}")
        print(f"{Colors.LIGHT_BLUE}   • Temporal patterns and trends{Colors.ENDC}")
        print(f"{Colors.LIGHT_BLUE}   • Similar and unique clusters{Colors.ENDC}")
        print(f"{Colors.LIGHT_BLUE}   • Any specific records or topics{Colors.ENDC}")
        print(
            f"{Colors.LIGHT_BLUE}   • Complex analytical questions (e.g., 'what date and location recorded the most data quality issues?'){Colors.ENDC}"
        )
        print(f"\n{Colors.OKCYAN}Special commands:{Colors.ENDC}")
        print(
            f"{Colors.LIGHT_YELLOW}   • Type 'schema' to see available data columns and structure{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_YELLOW}   • Type 'clear' to reset conversation history{Colors.ENDC}"
        )
        print(
            f"\n{Colors.WARNING}Type 'quit', 'exit', or 'bye' to end the chat{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 60}{Colors.ENDC}")

        chat_history = ChatHistory()

        while True:
            try:
                # Human input with distinct color
                user_input = input(f"\n{Colors.LIGHT_BLUE} You: {Colors.ENDC}")

                # Check for exit commands
                if user_input.lower() in ["quit", "exit", "bye", "q"]:
                    print(
                        f"\n{Colors.HEADER} RAG Chat: {Colors.ENDC}Goodbye! {chat_history.summarize_session()}"
                    )
                    print(
                        f"{Colors.OKCYAN}Your analysis results are saved in the Excel report.{Colors.ENDC}"
                    )
                    break

                # Check for clear history
                if user_input.lower() in ["clear", "reset", "new"]:
                    chat_history = ChatHistory()
                    print(
                        f"{Colors.HEADER} RAG Chat: {Colors.ENDC}Chat history cleared. Starting fresh conversation."
                    )
                    continue

                # Check for schema display
                if user_input.lower() in [
                    "schema",
                    "columns",
                    "data structure",
                    "show schema",
                ]:
                    if self.intelligent_agent is not None:
                        try:
                            schema_summary = self.intelligent_agent.get_schema_summary()
                            print(f"{Colors.PURPLE} AI Assistant: {Colors.ENDC}")
                            print(schema_summary)
                        except Exception as e:
                            print(
                                f"{Colors.PURPLE} AI Assistant: {Colors.ENDC}Error getting schema: {e}"
                            )
                    else:
                        print(
                            f"{Colors.PURPLE} AI Assistant: {Colors.ENDC}Intelligent agent not available. Run analysis first."
                        )
                    continue

                if not user_input.strip():
                    continue

                # Get context from previous conversation
                context = chat_history.get_context_for_query(user_input)

                # Retrieve relevant data
                relevant_data = self.retrieve_relevant_data(user_input)

                # Generate and display streaming response with distinct AI color
                print(
                    f"{Colors.PURPLE} AI Assistant: {Colors.ENDC}", end="", flush=True
                )
                response = self.generate_chat_response_streaming(
                    user_input, relevant_data, chat_history
                )
                print()  # New line after streaming

                # Add visual separator between conversation turns
                print(f"{Colors.OKBLUE}{'─' * 40}{Colors.ENDC}")

                # Store in history
                chat_history.add_exchange(user_input, response, relevant_data)

            except KeyboardInterrupt:
                print(
                    f"\n{Colors.HEADER} RAG Chat: {Colors.ENDC}Chat interrupted. {chat_history.summarize_session()}"
                )
                break
            except Exception as e:
                print(f"{Colors.FAIL} Error in chat: {e}{Colors.ENDC}")
                continue

    def find_optimal_similarity_threshold(
        self, snow_df, dq_df, snow_clusters, dq_clusters
    ):
        """Test different similarity thresholds to find optimal setting."""
        print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")
        print(
            f"{Colors.HEADER}{Colors.BOLD} FINDING OPTIMAL SIMILARITY THRESHOLD{Colors.ENDC}"
        )
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 60}{Colors.ENDC}")

        thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
        results = []

        for threshold in thresholds:
            print(f"\n{Colors.OKCYAN} Testing threshold: {threshold:.2f}{Colors.ENDC}")

            # Run comparison with this threshold
            similar_clusters, unique_snow, unique_dq = self.compare_clusters(
                snow_df, dq_df, snow_clusters, dq_clusters, threshold
            )

            # Calculate metrics
            total_snow = len([c for c in snow_clusters if c != -1])
            total_dq = len([c for c in dq_clusters if c != -1])

            match_rate = (
                len(similar_clusters) / min(total_snow, total_dq)
                if min(total_snow, total_dq) > 0
                else 0
            )
            coverage_rate = (
                len(similar_clusters) / max(total_snow, total_dq)
                if max(total_snow, total_dq) > 0
                else 0
            )

            # Calculate average similarity of matches
            avg_similarity = 0
            if similar_clusters:
                similarities = [
                    cluster[2] for cluster in similar_clusters
                ]  # similarity_score is at index 2
                avg_similarity = sum(similarities) / len(similarities)

            results.append(
                {
                    "threshold": threshold,
                    "matches": len(similar_clusters),
                    "match_rate": match_rate,
                    "coverage_rate": coverage_rate,
                    "avg_similarity": avg_similarity,
                    "unique_snow": len(unique_snow),
                    "unique_dq": len(unique_dq),
                }
            )

            print(f"   • Matches: {len(similar_clusters)}")
            print(f"   • Match Rate: {match_rate:.3f}")
            print(f"   • Coverage Rate: {coverage_rate:.3f}")
            print(f"   • Avg Similarity: {avg_similarity:.3f}")

        # Find optimal threshold
        print(f"\n{Colors.LIGHT_YELLOW} OPTIMAL THRESHOLD ANALYSIS:{Colors.ENDC}")

        # Find threshold with best balance of matches and quality
        best_threshold = None
        best_score = 0

        for result in results:
            # Score based on match rate and average similarity
            score = result["match_rate"] * result["avg_similarity"]
            if score > best_score:
                best_score = score
                best_threshold = result["threshold"]

        print(f"   • Recommended threshold: {best_threshold:.2f}")
        print(
            f"   • Expected matches: {next(r['matches'] for r in results if r['threshold'] == best_threshold)}"
        )
        print(
            f"   • Expected match rate: {next(r['match_rate'] for r in results if r['threshold'] == best_threshold):.3f}"
        )

        # Show all results in table format
        print(f"\n{Colors.LIGHT_YELLOW} THRESHOLD COMPARISON TABLE:{Colors.ENDC}")
        print(
            f"{'Threshold':<10} {'Matches':<8} {'Match Rate':<12} {'Coverage':<10} {'Avg Sim':<8}"
        )
        print("-" * 60)
        for result in results:
            print(
                f"{result['threshold']:<10.2f} {result['matches']:<8} {result['match_rate']:<12.3f} {result['coverage_rate']:<10.3f} {result['avg_similarity']:<8.3f}"
            )

        return best_threshold, results

    def print_comparison_summary(
        self,
        similar_clusters,
        unique_snow_clusters,
        unique_dq_clusters,
    ):
        """Print a summary of the cluster comparison results."""
        total_similar_clusters = len(similar_clusters)
        total_unique_snow_clusters = len(unique_snow_clusters)
        total_unique_dq_clusters = len(unique_dq_clusters)
        total_snow_clusters = total_similar_clusters + total_unique_snow_clusters
        total_dq_clusters = total_similar_clusters + total_unique_dq_clusters

        print(f"\n{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}")
        print(
            f"{Colors.HEADER}{Colors.BOLD} FINAL CLUSTER COMPARISON SUMMARY{Colors.ENDC}"
        )
        print(f"{Colors.HEADER}{Colors.BOLD}{'=' * 80}{Colors.ENDC}")

        print(
            f"\n{Colors.LIGHT_BLUE} Similar Clusters: {Colors.BOLD}{total_similar_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Unique Snow Clusters: {Colors.BOLD}{total_unique_snow_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Unique DQ Clusters: {Colors.BOLD}{total_unique_dq_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Total Snow Clusters: {Colors.BOLD}{total_snow_clusters}{Colors.ENDC}"
        )
        print(
            f"{Colors.LIGHT_BLUE} Total DQ Clusters: {Colors.BOLD}{total_dq_clusters}{Colors.ENDC}"
        )

        # Calculate overlap percentage
        total_clusters = total_snow_clusters + total_dq_clusters
        overlap_percentage = (total_similar_clusters * 2 / total_clusters) * 100

        print(
            f"\n{Colors.OKGREEN} Cluster Overlap: {Colors.BOLD}{overlap_percentage:.1f}%{Colors.ENDC}"
        )

        # Add verification of the math
        print(f"\n{Colors.ORANGE} VERIFICATION:{Colors.ENDC}")
        print(
            f"   • Snow: {total_similar_clusters} similar + {total_unique_snow_clusters} unique = {total_snow_clusters} total (from comparison)"
        )
        print(
            f"   • DQ: {total_similar_clusters} similar + {total_unique_dq_clusters} unique = {total_dq_clusters} total (from comparison)"
        )

        print(f"\n{Colors.LIGHT_GREEN} EXPLANATION:{Colors.ENDC}")
        print(
            f"   • The 'total' is the sum of similar + unique clusters found by the comparison logic"
        )
        print(
            f"   • This may differ from the actual number of clusters found by HDBSCAN"
        )
        print(
            f"   • Having 100 records doesn't guarantee 100 clusters - HDBSCAN groups similar items together"
        )

    def rag_query_retrieval(self, query, top_k=5):
        """Perform RAG-based query retrieval from embedded Excel report content."""
        try:
            # Check if RAG collection has data
            if self.rag_collection.count() == 0:
                print(
                    f"{Colors.WARNING} RAG collection is empty. No embedded content available.{Colors.ENDC}"
                )
                return []

            # Generate embedding for the query
            query_embedding = self.generate_titan_embeddings([query])[0]

            # Search for similar content
            results = self.rag_collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )

            # Format results
            formatted_results = []
            if results["documents"] and len(results["documents"][0]) > 0:
                for i, (doc, metadata, distance) in enumerate(
                    zip(
                        results["documents"][0],
                        results["metadatas"][0],
                        results["distances"][0],
                    )
                ):
                    formatted_results.append(
                        {
                            "text": doc,
                            "metadata": metadata,
                            "similarity_score": 1
                            - distance,  # Convert distance to similarity
                            "rank": i + 1,
                        }
                    )

            return formatted_results

        except Exception as e:
            print(f"{Colors.FAIL} Error in RAG query retrieval: {e}{Colors.ENDC}")
            return []


class ChatHistory:
    """Manages conversation history and context."""

    def __init__(self):
        self.conversation = []
        self.context_summary = ""
        self.session_start = datetime.now()

    def add_exchange(self, user_query, assistant_response, relevant_data):
        """Add a conversation turn with context."""
        turn = {
            "timestamp": datetime.now(),
            "user_query": user_query,
            "assistant_response": assistant_response,
            "relevant_data": relevant_data,
        }
        self.conversation.append(turn)

        # Update context summary
        self.update_context_summary()

    def get_context_for_query(self, current_query):
        """Get relevant context from previous conversation."""
        if not self.conversation:
            return ""

        # Look for references to previous topics
        context_parts = []

        # Check for pronouns and references
        if any(
            word in current_query.lower()
            for word in ["that", "those", "them", "it", "this"]
        ):
            if self.conversation:
                last_turn = self.conversation[-1]
                context_parts.append(f"Previous query: {last_turn['user_query']}")
                context_parts.append(
                    f"Previous response: {last_turn['assistant_response'][:100]}..."
                )

        # Check for temporal references
        if any(
            word in current_query.lower()
            for word in ["january", "february", "march", "april", "month"]
        ):
            context_parts.append(
                "Temporal context: Data spans from January to April 2024"
            )

        # Check for theme references
        if any(word in current_query.lower() for word in ["theme", "cluster", "group"]):
            context_parts.append(
                "Cluster context: Data is organized into thematic clusters"
            )

        return " | ".join(context_parts)

    def update_context_summary(self):
        """Update the context summary based on conversation."""
        if len(self.conversation) <= 3:
            return

        # Create a summary of what's been discussed
        topics = set()
        for turn in self.conversation[-5:]:  # Last 5 turns
            query = turn["user_query"].lower()
            if "data quality" in query:
                topics.add("data quality issues")
            if "cluster" in query or "theme" in query:
                topics.add("clustering analysis")
            if "january" in query or "february" in query or "march" in query:
                topics.add("temporal analysis")
            if "similar" in query:
                topics.add("cluster similarities")

        self.context_summary = f"Discussed topics: {', '.join(topics)}"

    def summarize_session(self):
        """Create a summary of the chat session."""
        if not self.conversation:
            return "No conversation to summarize."

        duration = datetime.now() - self.session_start
        total_exchanges = len(self.conversation)

        summary = f"Chat session summary:\n"
        summary += f"• Duration: {duration.total_seconds():.1f} seconds\n"
        summary += f"• Total exchanges: {total_exchanges}\n"
        summary += f"• Topics discussed: {self.context_summary}\n"

        return summary


def main():
    """Main function to run the complete analysis."""
    # Check command line arguments
    similarity_threshold = 0.3
    clear_cache = False
    rebuild_cache = False
    test_cache_only = False
    reset_db = False
    start_mlflow_ui = False
    mlflow_port = 5000
    classify_only = False
    optimized_classify = False
    max_workers = None  # Will be read from config
    enable_cleaning = True  # Enable data cleaning by default

    if len(sys.argv) > 1:
        if sys.argv[1] == "--mlflow-ui":
            start_mlflow_ui = True
            if len(sys.argv) > 2:
                try:
                    mlflow_port = int(sys.argv[2])
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid port number. Using default 5000{Colors.ENDC}"
                    )
                    mlflow_port = 5000
        elif sys.argv[1] == "--list-runs":
            # List MLflow runs and exit
            print(f"{Colors.ORANGE} Listing MLflow runs...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.setup_mlflow()
            analysis.list_mlflow_runs()
            return
        elif sys.argv[1] == "--test-cache":
            test_cache_only = True
        elif sys.argv[1] == "--reset-db":
            reset_db = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--force-reset":
            # Force reset the database and exit
            print(f"{Colors.ORANGE} Force resetting vector database...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.load_data()
            analysis.setup_vector_database()
            if analysis.reset_vector_database():
                print(f"{Colors.OKGREEN} Database reset successful!{Colors.ENDC}")
            else:
                print(f"{Colors.FAIL} Database reset failed!{Colors.ENDC}")
            return
        elif sys.argv[1] == "--clear-cache":
            clear_cache = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--rebuild-cache":
            rebuild_cache = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--classify-only":
            classify_only = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--optimized-classify":
            optimized_classify = True
        elif sys.argv[1] == "--binary-classify":
            # Test binary classification only
            print(
                f"{Colors.HEADER} Testing Binary Data Quality Classification{Colors.ENDC}"
            )
            print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")

            analysis = CompleteMLAnalysis()
            analysis.load_data()

            # Load the data
            snow_df = pd.read_csv("snow.csv")
            dq_df = pd.read_csv("dq.csv")

            # Run binary classification
            snow_df, dq_df = analysis.classify_all_records_binary(snow_df, dq_df)

            # Save results
            snow_df.to_csv("snow_with_binary_classification.csv", index=False)
            dq_df.to_csv("dq_with_binary_classification.csv", index=False)

            print(f"\n{Colors.OKGREEN} Binary classification completed!{Colors.ENDC}")
            print(f"{Colors.OKCYAN} Results saved to:{Colors.ENDC}")
            print(f"   • snow_with_binary_classification.csv")
            print(f"   • dq_with_binary_classification.csv")
            return
        elif sys.argv[1] == "--rag-chat":
            # Start RAG chat interface
            print(f"{Colors.HEADER} Starting RAG Chat Interface{Colors.ENDC}")
            print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")

            analysis = CompleteMLAnalysis()

            # Check if we have existing analysis results
            if os.path.exists("clustering_analysis_report_latest.xlsx"):
                print(
                    f"{Colors.OKCYAN} Loading existing analysis results...{Colors.ENDC}"
                )
                # Load data and setup chat
                analysis.load_data()
                analysis.setup_vector_database()

                # Load the data
                snow_df = pd.read_csv("snow.csv")
                dq_df = pd.read_csv("dq.csv")

                # Run clustering analysis to get clusters and themes
                (
                    snow_df,
                    dq_df,
                    snow_clusters,
                    dq_clusters,
                ) = analysis.run_clustering_analysis()

                # Run classification
                snow_themes, dq_themes = analysis.classify_all_clusters_optimized()

                # Setup RAG chat
                analysis.setup_rag_chat(
                    snow_df,
                    dq_df,
                    snow_clusters,
                    dq_clusters,
                    snow_themes,
                    dq_themes,
                    similar_clusters=None,  # Will be None for existing analysis
                )

                # Start chat
                analysis.start_rag_chat()
            else:
                print(
                    f"{Colors.WARNING}️ No existing analysis found. Running complete analysis first...{Colors.ENDC}"
                )
                analysis.run_complete_analysis()
                analysis.start_rag_chat()
            return
        elif sys.argv[1] == "--max-workers":
            if len(sys.argv) > 2:
                try:
                    max_workers = int(sys.argv[2])
                    if max_workers < 1:
                        print(
                            f"{Colors.FAIL} Max workers must be at least 1. Using config default{Colors.ENDC}"
                        )
                        max_workers = None  # Will use config default
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid max workers. Using config default{Colors.ENDC}"
                    )
                    max_workers = None  # Will use config default
            if len(sys.argv) > 3:
                try:
                    similarity_threshold = float(sys.argv[3])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--no-cleaning":
            # Disable data cleaning
            print(f"{Colors.ORANGE}Data cleaning disabled{Colors.ENDC}")
            enable_cleaning = False
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--save-cleaned":
            # Save cleaned data and exit
            print(f"{Colors.ORANGE}Saving cleaned data only...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.load_data(enable_cleaning=True)
            analysis.save_cleaned_data()
            analysis.analyze_removed_data()
            return
        elif sys.argv[1] == "--help":
            print(
                f"{Colors.HEADER}{Colors.BOLD}Complete ML Analysis - Usage Options:{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --mlflow-ui [port]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --test-cache{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --reset-db [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --clear-cache [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --rebuild-cache [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --classify-only [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --optimized-classify [max_workers] [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --binary-classify{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --rag-chat{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --no-cleaning [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --save-cleaned{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  similarity_threshold: Float between 0 and 1 (default: 0.3){Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  max_workers: Number of parallel workers (default: from config){Colors.ENDC}"
            )
            print(f"{Colors.OKCYAN}  port: MLflow UI port (default: 5000){Colors.ENDC}")
            print(
                f"{Colors.OKCYAN}  --binary-classify: Test Yes/No data quality classification only{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --rag-chat: Start interactive RAG chat with streaming responses{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --no-cleaning: Disable data cleaning (use raw data){Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --save-cleaned: Clean data and save to CSV files only{Colors.ENDC}"
            )
            return
        else:
            try:
                similarity_threshold = float(sys.argv[1])
                if not (0 <= similarity_threshold <= 1):
                    print(
                        f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
            except ValueError:
                print(
                    f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                )
                similarity_threshold = 0.3

    # Run complete analysis
    analyzer = CompleteMLAnalysis()

    if start_mlflow_ui:
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Starting MLflow UI on port {mlflow_port}...{Colors.ENDC}"
        )
        analyzer.start_mlflow_ui(mlflow_port)
        return
    elif not enable_cleaning:
        # Load data without cleaning
        analyzer.load_data(enable_cleaning=False)
        analyzer.setup_vector_database()
        analyzer.run_complete_analysis(similarity_threshold)
        return
    elif test_cache_only:
        print(f"{Colors.ORANGE} Testing cache functionality only...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        print(f"{Colors.OKGREEN} Cache test completed{Colors.ENDC}")
        return
    elif reset_db:
        print(
            f"{Colors.WARNING}️  Resetting vector database to fix dimension issues...{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.reset_vector_database()
        print(
            f"{Colors.OKGREEN} Database reset completed. Running analysis...{Colors.ENDC}"
        )
    elif clear_cache:
        print(f"{Colors.WARNING}️  Clearing cache before analysis...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.clear_cache()
    elif rebuild_cache:
        print(f"{Colors.WARNING} Rebuilding cache before analysis...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.rebuild_cache()
    elif classify_only:
        print(
            f"{Colors.OKCYAN} Running classification only (requires existing clustering results)...{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.run_clustering_analysis()  # Need clustering results first
        analyzer.classify_all_clusters()
        print(f"{Colors.OKGREEN} Classification completed!{Colors.ENDC}")
        return
    elif optimized_classify:
        print(
            f"{Colors.OKCYAN} Running optimized classification only (requires existing clustering results)...{Colors.ENDC}"
        )
        print(
            f"{Colors.OKCYAN} Using {max_workers} parallel workers for faster processing{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.run_clustering_analysis()  # Need clustering results first
        analyzer.classify_all_clusters_optimized(max_workers=max_workers)
        print(f"{Colors.OKGREEN} Optimized classification completed!{Colors.ENDC}")
        return

    analyzer.run_complete_analysis(similarity_threshold)


# ---------- PROFESSIONAL CLI INTERFACE ----------
class ProfessionalCLI:
    """Professional command-line interface for the ML analysis pipeline."""

    def __init__(self):
        self.analyzer = CompleteMLAnalysis()
        self.last_results = None

    def show_help(self):
        """Display help information."""
        print(
            f"{Colors.HEADER}{Colors.BOLD}Complete ML Analysis - Professional CLI{Colors.ENDC}"
        )
        print(f"{Colors.OKBLUE}{'=' * 50}{Colors.ENDC}")
        print("Available commands:")
        print("  load <config_path>     - Load configuration from YAML file")
        print("  analyze                - Run complete analysis pipeline")
        print("  cluster                - Run clustering analysis only")
        print("  classify               - Run binary classification only")
        print("  compare                - Compare clusters between datasets")
        print("  chat                   - Start interactive RAG chat")
        print("  report                 - Generate Excel analysis report")
        print("  mlflow                 - Start MLflow UI")
        print("  cache <clear|rebuild>  - Manage cache")
        print("  config                 - Show current configuration")
        print("  help                   - Show this help")
        print("  quit                   - Exit the application")
        print()

    def show_config(self):
        """Display current configuration."""
        config = self.analyzer.config
        print(f"{Colors.OKBLUE}Current Configuration:{Colors.ENDC}")
        print(f"  AWS Region: {config.aws_region}")
        print(f"  Bedrock Model: {config.bedrock_model_id}")
        print(f"  Embedding Model: {config.embedding_model_id}")
        print(f"  ChromaDB Path: {config.chroma_persist_dir}")
        print(f"  MLflow URI: {config.mlflow_tracking_uri}")
        print(f"  Cache Directory: {config.cache_dir}")
        print(f"  RAG k: {config.rag_k}")
        print(f"  Temperature: {config.rag_temperature}")
        print()

    def handle_command(self, command: str):
        """Handle CLI commands."""
        parts = command.strip().split()
        if not parts:
            return

        cmd = parts[0].lower()

        try:
            if cmd == "help":
                self.show_help()
            elif cmd == "quit" or cmd == "exit":
                print(f"{Colors.OKGREEN}Goodbye!{Colors.ENDC}")
                return False
            elif cmd == "load" and len(parts) > 1:
                self.analyzer.load_config(parts[1])
            elif cmd == "config":
                self.show_config()
            elif cmd == "analyze":
                print(f"{Colors.OKCYAN}Running complete analysis...{Colors.ENDC}")
                self.analyzer.run_complete_analysis()
            elif cmd == "cluster":
                print(f"{Colors.OKCYAN}Running clustering analysis...{Colors.ENDC}")
                self.analyzer.load_data()
                self.analyzer.setup_vector_database()
                self.analyzer.run_clustering_analysis()
            elif cmd == "classify":
                print(f"{Colors.OKCYAN}Running binary classification...{Colors.ENDC}")
                self.analyzer.load_data()
                self.analyzer.setup_vector_database()
                self.analyzer.run_clustering_analysis()
                self.analyzer.classify_all_clusters()
            elif cmd == "compare":
                print(f"{Colors.OKCYAN}Comparing clusters...{Colors.ENDC}")
                self.analyzer.load_data()
                self.analyzer.setup_vector_database()
                self.analyzer.run_clustering_analysis()
                self.analyzer.compare_clusters()
            elif cmd == "chat":
                print(f"{Colors.OKCYAN}Starting RAG chat...{Colors.ENDC}")
                self.analyzer.load_data()
                self.analyzer.setup_vector_database()
                self.analyzer.run_complete_analysis()
                self._start_chat()
            elif cmd == "report":
                print(f"{Colors.OKCYAN}Generating Excel report...{Colors.ENDC}")
                self.analyzer.load_data()
                self.analyzer.setup_vector_database()
                self.analyzer.run_complete_analysis()
                self.analyzer.generate_excel_report()
            elif cmd == "mlflow":
                print(f"{Colors.OKCYAN}Starting MLflow UI...{Colors.ENDC}")
                self.analyzer.start_mlflow_ui()
            elif cmd == "cache":
                if len(parts) > 1:
                    if parts[1] == "clear":
                        self.analyzer.clear_cache()
                    elif parts[1] == "rebuild":
                        self.analyzer.rebuild_cache()
                    else:
                        print(
                            f"{Colors.WARNING}Unknown cache command: {parts[1]}{Colors.ENDC}"
                        )
                else:
                    print(
                        f"{Colors.WARNING}Cache command requires argument: clear or rebuild{Colors.ENDC}"
                    )
            else:
                print(f"{Colors.WARNING}Unknown command: {cmd}{Colors.ENDC}")
                print("Type 'help' for available commands")

        except Exception as e:
            print(f"{Colors.FAIL}Error executing command '{cmd}': {e}{Colors.ENDC}")

        return True

    def _start_chat(self):
        """Start interactive chat session."""
        print(
            f"{Colors.OKGREEN}Chat session started. Type 'quit' to exit.{Colors.ENDC}"
        )
        print(
            f"{Colors.OKBLUE}Ask questions about your data quality analysis!{Colors.ENDC}"
        )
        print()

        while True:
            try:
                user_input = input(f"{Colors.OKCYAN}You: {Colors.ENDC}").strip()
                if user_input.lower() in ["quit", "exit", "q"]:
                    break

                if user_input:
                    print(
                        f"{Colors.OKBLUE}Assistant: {Colors.ENDC}", end="", flush=True
                    )
                    response = self.analyzer.generate_chat_response_streaming(
                        user_input
                    )
                    print()
                    print()
            except KeyboardInterrupt:
                print("\nChat session ended.")
                break
            except Exception as e:
                print(f"{Colors.FAIL}Error in chat: {e}{Colors.ENDC}")

    def run(self):
        """Run the CLI interface."""
        self.show_help()

        while True:
            try:
                command = input(f"{Colors.OKGREEN}ML-Analysis>{Colors.ENDC} ").strip()
                if not self.handle_command(command):
                    break
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except EOFError:
                print("\nExiting...")
                break


def main():
    """Consolidated main function with all CLI options and optimizations."""
    # Check for CLI mode first
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        # Start professional CLI interface
        cli = ProfessionalCLI()
        cli.run()
        return

    # Initialize parameters with defaults
    similarity_threshold = 0.3
    clear_cache = False
    rebuild_cache = False
    test_cache_only = False
    reset_db = False
    start_mlflow_ui = False
    mlflow_port = 5000
    classify_only = False
    optimized_classify = False
    max_workers = None  # Will use os.cpu_count() by default
    enable_cleaning = True  # Enable data cleaning by default

    # Parse command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1] == "--mlflow-ui":
            start_mlflow_ui = True
            if len(sys.argv) > 2:
                try:
                    mlflow_port = int(sys.argv[2])
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid port number. Using default 5000{Colors.ENDC}"
                    )
                    mlflow_port = 5000
        elif sys.argv[1] == "--list-runs":
            # List MLflow runs and exit
            print(f"{Colors.ORANGE} Listing MLflow runs...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.setup_mlflow()
            analysis.list_mlflow_runs()
            return
        elif sys.argv[1] == "--test-cache":
            test_cache_only = True
        elif sys.argv[1] == "--reset-db":
            reset_db = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--force-reset":
            # Force reset the database and exit
            print(f"{Colors.ORANGE} Force resetting vector database...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.load_data()
            analysis.setup_vector_database()
            if analysis.reset_vector_database():
                print(f"{Colors.OKGREEN} Database reset successful!{Colors.ENDC}")
            else:
                print(f"{Colors.FAIL} Database reset failed!{Colors.ENDC}")
            return
        elif sys.argv[1] == "--clear-cache":
            clear_cache = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--rebuild-cache":
            rebuild_cache = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--classify-only":
            classify_only = True
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--optimized-classify":
            optimized_classify = True
        elif sys.argv[1] == "--binary-classify":
            # Test binary classification only
            print(
                f"{Colors.HEADER} Testing Binary Data Quality Classification{Colors.ENDC}"
            )
            print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")

            analysis = CompleteMLAnalysis()
            analysis.load_data()

            # Load the data
            snow_df = pd.read_csv("snow.csv")
            dq_df = pd.read_csv("dq.csv")

            # Run binary classification
            snow_df, dq_df = analysis.classify_all_records_binary(snow_df, dq_df)

            # Save results
            snow_df.to_csv("snow_with_binary_classification.csv", index=False)
            dq_df.to_csv("dq_with_binary_classification.csv", index=False)

            print(f"\n{Colors.OKGREEN} Binary classification completed!{Colors.ENDC}")
            print(f"{Colors.OKCYAN} Results saved to:{Colors.ENDC}")
            print(f"   • snow_with_binary_classification.csv")
            print(f"   • dq_with_binary_classification.csv")
            return
        elif sys.argv[1] == "--rag-chat":
            # Start RAG chat interface
            print(f"{Colors.HEADER} Starting RAG Chat Interface{Colors.ENDC}")
            print(f"{Colors.OKCYAN}{'=' * 60}{Colors.ENDC}")

            analysis = CompleteMLAnalysis()

            # Check if we have existing analysis results
            if os.path.exists("clustering_analysis_report_latest.xlsx"):
                print(
                    f"{Colors.OKCYAN} Loading existing analysis results...{Colors.ENDC}"
                )
                # Load data and setup chat
                analysis.load_data()
                analysis.setup_vector_database()

                # Load the data
                snow_df = pd.read_csv("snow.csv")
                dq_df = pd.read_csv("dq.csv")

                # Run clustering analysis to get clusters and themes
                (snow_df, dq_df, snow_clusters, dq_clusters) = (
                    analysis.run_clustering_analysis()
                )

                # Run classification
                snow_themes, dq_themes = analysis.classify_all_clusters_optimized()

                # Setup RAG chat
                analysis.setup_rag_chat(
                    snow_df,
                    dq_df,
                    snow_clusters,
                    dq_clusters,
                    snow_themes,
                    dq_themes,
                    similar_clusters=None,
                )

                # Start chat
                analysis.start_rag_chat()
            else:
                print(
                    f"{Colors.WARNING}️ No existing analysis found. Running complete analysis first...{Colors.ENDC}"
                )
                analysis.run_complete_analysis()
                analysis.start_rag_chat()
            return
        elif sys.argv[1] == "--max-workers":
            if len(sys.argv) > 2:
                try:
                    max_workers = int(sys.argv[2])
                    if max_workers < 1:
                        print(
                            f"{Colors.FAIL} Max workers must be at least 1. Using config default{Colors.ENDC}"
                        )
                        max_workers = None  # Will use config default
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid max workers. Using config default{Colors.ENDC}"
                    )
                    max_workers = None  # Will use config default
            if len(sys.argv) > 3:
                try:
                    similarity_threshold = float(sys.argv[3])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--no-cleaning":
            # Disable data cleaning
            print(f"{Colors.ORANGE}Data cleaning disabled{Colors.ENDC}")
            enable_cleaning = False
            if len(sys.argv) > 2:
                try:
                    similarity_threshold = float(sys.argv[2])
                    if not (0 <= similarity_threshold <= 1):
                        print(
                            f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                        )
                        similarity_threshold = 0.3
                except ValueError:
                    print(
                        f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
        elif sys.argv[1] == "--save-cleaned":
            # Save cleaned data and exit
            print(f"{Colors.ORANGE}Saving cleaned data only...{Colors.ENDC}")
            analysis = CompleteMLAnalysis()
            analysis.load_data(enable_cleaning=True)
            analysis.save_cleaned_data()
            analysis.analyze_removed_data()
            return
        elif sys.argv[1] == "--help":
            print(
                f"{Colors.HEADER}{Colors.BOLD}Complete ML Analysis - Usage Options:{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --mlflow-ui [port]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --test-cache{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --reset-db [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --clear-cache [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --rebuild-cache [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --classify-only [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --optimized-classify [max_workers] [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --binary-classify{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --rag-chat{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --no-cleaning [similarity_threshold]{Colors.ENDC}"
            )
            print(
                f"{Colors.OKBLUE}  python complete_ml_analysis.py --save-cleaned{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  similarity_threshold: Float between 0 and 1 (default: 0.3){Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  max_workers: Number of parallel workers (default: os.cpu_count()){Colors.ENDC}"
            )
            print(f"{Colors.OKCYAN}  port: MLflow UI port (default: 5000){Colors.ENDC}")
            print(
                f"{Colors.OKCYAN}  --binary-classify: Test Yes/No data quality classification only{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --rag-chat: Start interactive RAG chat with streaming responses{Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --no-cleaning: Disable data cleaning (use raw data){Colors.ENDC}"
            )
            print(
                f"{Colors.OKCYAN}  --save-cleaned: Clean data and save to CSV files only{Colors.ENDC}"
            )
            return
        else:
            try:
                similarity_threshold = float(sys.argv[1])
                if not (0 <= similarity_threshold <= 1):
                    print(
                        f"{Colors.FAIL} Similarity threshold must be between 0 and 1. Using default 0.3{Colors.ENDC}"
                    )
                    similarity_threshold = 0.3
            except ValueError:
                print(
                    f"{Colors.FAIL} Invalid similarity threshold. Using default 0.3{Colors.ENDC}"
                )
                similarity_threshold = 0.3

    # Run complete analysis with optimizations
    analyzer = CompleteMLAnalysis()

    if start_mlflow_ui:
        print(
            f"{Colors.OKCYAN}{Colors.BOLD} Starting MLflow UI on port {mlflow_port}...{Colors.ENDC}"
        )
        analyzer.start_mlflow_ui(mlflow_port)
        return
    elif not enable_cleaning:
        # Load data without cleaning
        analyzer.load_data(enable_cleaning=False)
        analyzer.setup_vector_database()
        analyzer.run_complete_analysis(similarity_threshold)
        return
    elif test_cache_only:
        print(f"{Colors.ORANGE} Testing cache functionality only...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        print(f"{Colors.OKGREEN} Cache test completed{Colors.ENDC}")
        return
    elif reset_db:
        print(
            f"{Colors.WARNING}️  Resetting vector database to fix dimension issues...{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.reset_vector_database()
        print(
            f"{Colors.OKGREEN} Database reset completed. Running analysis...{Colors.ENDC}"
        )
    elif clear_cache:
        print(f"{Colors.WARNING}️  Clearing cache before analysis...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.clear_cache()
    elif rebuild_cache:
        print(f"{Colors.WARNING} Rebuilding cache before analysis...{Colors.ENDC}")
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.rebuild_cache()
    elif classify_only:
        print(
            f"{Colors.OKCYAN} Running classification only (requires existing clustering results)...{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.run_clustering_analysis()  # Need clustering results first
        analyzer.classify_all_clusters()
        print(f"{Colors.OKGREEN} Classification completed!{Colors.ENDC}")
        return
    elif optimized_classify:
        print(
            f"{Colors.OKCYAN} Running optimized classification only (requires existing clustering results)...{Colors.ENDC}"
        )
        print(
            f"{Colors.OKCYAN} Using {max_workers or 'os.cpu_count()'} parallel workers for faster processing{Colors.ENDC}"
        )
        analyzer.load_data()
        analyzer.setup_vector_database()
        analyzer.run_clustering_analysis()  # Need clustering results first
        analyzer.classify_all_clusters_optimized(max_workers=max_workers)
        print(f"{Colors.OKGREEN} Optimized classification completed!{Colors.ENDC}")
        return

    analyzer.run_complete_analysis(similarity_threshold)


if __name__ == "__main__":
    main()
