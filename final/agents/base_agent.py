"""
Base Agent Class for Intelligent Agents

This module provides the base class that all intelligent agents inherit from,
providing common functionality like logging, error handling, and configuration management.
"""

import logging
import json
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from datetime import datetime


class BaseAgent(ABC):
    """
    Base class for all intelligent agents in the ML analysis system.
    
    Provides common functionality like:
    - Logging and error handling
    - Configuration management
    - Performance monitoring
    - State management
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the base agent.
        
        Args:
            name: Name of the agent
            config: Configuration dictionary for the agent
        """
        self.name = name
        self.config = config or {}
        self.logger = self._setup_logger()
        self.start_time = time.time()
        self.metrics = {
            'queries_processed': 0,
            'successful_operations': 0,
            'failed_operations': 0,
            'total_processing_time': 0.0
        }
        
        self.logger.info(f"Initialized {self.name} agent")
    
    def _setup_logger(self) -> logging.Logger:
        """Setup logging for the agent."""
        logger = logging.getLogger(f"agent.{self.name}")
        logger.setLevel(logging.INFO)
        
        # Create console handler if it doesn't exist
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def log_operation(self, operation: str, success: bool, duration: float = None):
        """Log an operation with metrics tracking."""
        if success:
            self.metrics['successful_operations'] += 1
            self.logger.info(f"Operation '{operation}' completed successfully")
        else:
            self.metrics['failed_operations'] += 1
            self.logger.error(f"Operation '{operation}' failed")
        
        if duration:
            self.metrics['total_processing_time'] += duration
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        uptime = time.time() - self.start_time
        return {
            **self.metrics,
            'uptime_seconds': uptime,
            'operations_per_minute': (self.metrics['queries_processed'] / (uptime / 60)) if uptime > 0 else 0,
            'success_rate': (
                self.metrics['successful_operations'] / 
                (self.metrics['successful_operations'] + self.metrics['failed_operations'])
                if (self.metrics['successful_operations'] + self.metrics['failed_operations']) > 0 else 0
            )
        }
    
    def reset_metrics(self):
        """Reset performance metrics."""
        self.metrics = {
            'queries_processed': 0,
            'successful_operations': 0,
            'failed_operations': 0,
            'total_processing_time': 0.0
        }
        self.start_time = time.time()
        self.logger.info(f"Reset metrics for {self.name} agent")
    
    def save_state(self, filepath: str):
        """Save agent state to file."""
        try:
            state = {
                'name': self.name,
                'config': self.config,
                'metrics': self.metrics,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(filepath, 'w') as f:
                json.dump(state, f, indent=2)
            
            self.logger.info(f"Saved state to {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to save state: {e}")
            return False
    
    def load_state(self, filepath: str) -> bool:
        """Load agent state from file."""
        try:
            with open(filepath, 'r') as f:
                state = json.load(f)
            
            if state.get('name') == self.name:
                self.config = state.get('config', self.config)
                self.metrics = state.get('metrics', self.metrics)
                self.logger.info(f"Loaded state from {filepath}")
                return True
            else:
                self.logger.warning(f"State file name mismatch: expected {self.name}, got {state.get('name')}")
                return False
        except Exception as e:
            self.logger.error(f"Failed to load state: {e}")
            return False
    
    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """
        Process input data and return results.
        
        Args:
            input_data: Input data to process
            
        Returns:
            Processed results
        """
        pass
    
    def validate_input(self, input_data: Any) -> bool:
        """
        Validate input data before processing.
        
        Args:
            input_data: Input data to validate
            
        Returns:
            True if input is valid, False otherwise
        """
        return input_data is not None
    
    def cleanup(self):
        """Cleanup resources before shutdown."""
        self.logger.info(f"Cleaning up {self.name} agent")
        # Override in subclasses if needed
