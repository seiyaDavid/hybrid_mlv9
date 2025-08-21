"""
Orchestration Agent for ML Analysis System

This agent coordinates and manages the overall analysis workflow, ensuring proper
sequencing of operations and resource management across all analysis components.
"""

import time
import json
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from .base_agent import BaseAgent


class OrchestrationAgent(BaseAgent):
    """
    Orchestration Agent that coordinates the overall ML analysis workflow.
    
    Responsibilities:
    - Manage analysis pipeline execution order
    - Coordinate between different agents
    - Handle resource allocation and optimization
    - Monitor overall system performance
    - Provide workflow status and progress tracking
    """
    
    def __init__(self, bedrock_client=None, claude_model_id=None, config: Optional[Dict[str, Any]] = None):
        """Initialize the Orchestration Agent."""
        super().__init__("Orchestration", config)
        
        # LLM integration
        self.bedrock_client = bedrock_client
        self.claude_model_id = claude_model_id
        
        # Workflow stages and their dependencies
        self.workflow_stages = {
            'data_loading': {
                'dependencies': [],
                'estimated_duration': 30,
                'status': 'pending',
                'description': 'Loading and validating input datasets'
            },
            'preprocessing': {
                'dependencies': ['data_loading'],
                'estimated_duration': 60,
                'status': 'pending',
                'description': 'Cleaning and preparing data for analysis'
            },
            'clustering': {
                'dependencies': ['preprocessing'],
                'estimated_duration': 300,
                'status': 'pending',
                'description': 'Performing UMAP + HDBSCAN clustering with optimization'
            },
            'classification': {
                'dependencies': ['clustering'],
                'estimated_duration': 180,
                'status': 'pending',
                'description': 'Binary classification of data quality issues'
            },
            'comparison': {
                'dependencies': ['clustering'],
                'estimated_duration': 120,
                'status': 'pending',
                'description': 'Comparing clusters and finding similarities'
            },
            'reporting': {
                'dependencies': ['classification', 'comparison'],
                'estimated_duration': 90,
                'status': 'pending',
                'description': 'Generating comprehensive Excel reports'
            },
            'rag_setup': {
                'dependencies': ['reporting'],
                'estimated_duration': 60,
                'status': 'pending',
                'description': 'Setting up RAG chat system with intelligent agents'
            }
        }
        
        self.current_stage = None
        self.stage_start_time = None
        self.overall_progress = 0.0
        self.agent_coordination = {}
        
    def process(self, workflow_request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a workflow request and coordinate the analysis pipeline.
        
        Args:
            workflow_request: Dictionary containing workflow parameters
            
        Returns:
            Dictionary with workflow status and results
        """
        start_time = time.time()
        
        try:
            self.logger.info("Starting workflow orchestration")
            
            # Validate workflow request
            if not self.validate_workflow_request(workflow_request):
                raise ValueError("Invalid workflow request")
            
            # Initialize workflow
            self.initialize_workflow(workflow_request)
            
            # Execute workflow stages
            results = self.execute_workflow()
            
            # Generate workflow summary with LLM
            summary = self.generate_workflow_summary_with_llm(results)
            
            duration = time.time() - start_time
            self.log_operation("workflow_orchestration", True, duration)
            
            return {
                'status': 'completed',
                'workflow_summary': summary,
                'results': results,
                'duration': duration,
                'stages_completed': self.get_completed_stages()
            }
            
        except Exception as e:
            duration = time.time() - start_time
            self.log_operation("workflow_orchestration", False, duration)
            self.logger.error(f"Workflow orchestration failed: {e}")
            
            return {
                'status': 'failed',
                'error': str(e),
                'duration': duration
            }
    
    def validate_workflow_request(self, request: Dict[str, Any]) -> bool:
        """Validate the workflow request parameters."""
        required_fields = ['analysis_type', 'datasets']
        
        for field in required_fields:
            if field not in request:
                self.logger.error(f"Missing required field: {field}")
                return False
        
        if request['analysis_type'] not in ['complete', 'clustering_only', 'classification_only']:
            self.logger.error(f"Invalid analysis type: {request['analysis_type']}")
            return False
        
        return True
    
    def initialize_workflow(self, request: Dict[str, Any]):
        """Initialize the workflow based on the request."""
        self.logger.info(f"Initializing workflow for {request['analysis_type']} analysis")
        
        # Reset workflow stages
        for stage in self.workflow_stages:
            self.workflow_stages[stage]['status'] = 'pending'
        
        # Adjust workflow based on analysis type
        if request['analysis_type'] == 'clustering_only':
            # Skip classification and comparison
            self.workflow_stages['classification']['status'] = 'skipped'
            self.workflow_stages['comparison']['status'] = 'skipped'
            self.workflow_stages['reporting']['dependencies'] = ['clustering']
        
        elif request['analysis_type'] == 'classification_only':
            # Skip clustering, assume it's already done
            self.workflow_stages['clustering']['status'] = 'completed'
            self.workflow_stages['preprocessing']['status'] = 'completed'
        
        self.current_stage = None
        self.overall_progress = 0.0
    
    def execute_workflow(self) -> Dict[str, Any]:
        """Execute the workflow stages in the correct order."""
        results = {}
        
        # Get execution order based on dependencies
        execution_order = self.get_execution_order()
        
        for stage_name in execution_order:
            stage_info = self.workflow_stages[stage_name]
            
            if stage_info['status'] == 'skipped':
                self.logger.info(f"Skipping stage: {stage_name}")
                continue
            
            if stage_info['status'] == 'completed':
                self.logger.info(f"Stage already completed: {stage_name}")
                continue
            
            # Execute stage
            self.current_stage = stage_name
            self.stage_start_time = time.time()
            
            self.logger.info(f"Executing stage: {stage_name}")
            stage_result = self.execute_stage(stage_name)
            
            if stage_result['status'] == 'success':
                self.workflow_stages[stage_name]['status'] = 'completed'
                results[stage_name] = stage_result['data']
                self.update_progress()
            else:
                self.workflow_stages[stage_name]['status'] = 'failed'
                raise Exception(f"Stage {stage_name} failed: {stage_result['error']}")
        
        return results
    
    def get_execution_order(self) -> List[str]:
        """Get the correct execution order based on dependencies."""
        # Simple topological sort for dependencies
        visited = set()
        order = []
        
        def visit(stage):
            if stage in visited:
                return
            visited.add(stage)
            
            for dep in self.workflow_stages[stage]['dependencies']:
                visit(dep)
            
            order.append(stage)
        
        for stage in self.workflow_stages:
            if stage not in visited:
                visit(stage)
        
        return order
    
    def execute_stage(self, stage_name: str) -> Dict[str, Any]:
        """Execute a specific workflow stage."""
        try:
            if stage_name == 'data_loading':
                return self.execute_data_loading()
            elif stage_name == 'preprocessing':
                return self.execute_preprocessing()
            elif stage_name == 'clustering':
                return self.execute_clustering()
            elif stage_name == 'classification':
                return self.execute_classification()
            elif stage_name == 'comparison':
                return self.execute_comparison()
            elif stage_name == 'reporting':
                return self.execute_reporting()
            elif stage_name == 'rag_setup':
                return self.execute_rag_setup()
            else:
                raise ValueError(f"Unknown stage: {stage_name}")
                
        except Exception as e:
            self.logger.error(f"Stage {stage_name} execution failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def execute_data_loading(self) -> Dict[str, Any]:
        """Execute data loading stage."""
        # Simulate data loading
        time.sleep(2)
        return {'status': 'success', 'data': {'datasets_loaded': 2}}
    
    def execute_preprocessing(self) -> Dict[str, Any]:
        """Execute preprocessing stage."""
        # Simulate preprocessing
        time.sleep(3)
        return {'status': 'success', 'data': {'texts_processed': 100}}
    
    def execute_clustering(self) -> Dict[str, Any]:
        """Execute clustering stage."""
        # Simulate clustering
        time.sleep(5)
        return {'status': 'success', 'data': {'clusters_created': 10}}
    
    def execute_classification(self) -> Dict[str, Any]:
        """Execute classification stage."""
        # Simulate classification
        time.sleep(3)
        return {'status': 'success', 'data': {'themes_generated': 10}}
    
    def execute_comparison(self) -> Dict[str, Any]:
        """Execute comparison stage."""
        # Simulate comparison
        time.sleep(2)
        return {'status': 'success', 'data': {'similar_clusters': 3}}
    
    def execute_reporting(self) -> Dict[str, Any]:
        """Execute reporting stage."""
        # Simulate reporting
        time.sleep(2)
        return {'status': 'success', 'data': {'reports_generated': 1}}
    
    def execute_rag_setup(self) -> Dict[str, Any]:
        """Execute RAG setup stage."""
        # Simulate RAG setup
        time.sleep(2)
        return {'status': 'success', 'data': {'rag_ready': True}}
    
    def update_progress(self):
        """Update overall progress based on completed stages."""
        total_stages = len([s for s in self.workflow_stages.values() if s['status'] != 'skipped'])
        completed_stages = len([s for s in self.workflow_stages.values() if s['status'] == 'completed'])
        
        if total_stages > 0:
            self.overall_progress = (completed_stages / total_stages) * 100
    
    def generate_workflow_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a summary of the workflow execution."""
        return {
            'total_stages': len(self.workflow_stages),
            'completed_stages': len([s for s in self.workflow_stages.values() if s['status'] == 'completed']),
            'failed_stages': len([s for s in self.workflow_stages.values() if s['status'] == 'failed']),
            'skipped_stages': len([s for s in self.workflow_stages.values() if s['status'] == 'skipped']),
            'overall_progress': self.overall_progress,
            'results_summary': results
        }
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status."""
        return {
            'current_stage': self.current_stage,
            'overall_progress': self.overall_progress,
            'stage_status': {name: info['status'] for name, info in self.workflow_stages.items()},
            'metrics': self.get_performance_metrics()
        }
    
    def coordinate_agents(self, agents: Dict[str, Any]) -> Dict[str, Any]:
        """Coordinate multiple agents for parallel processing."""
        self.agent_coordination = agents
        results = {}
        
        # Execute agents in parallel where possible
        with ThreadPoolExecutor(max_workers=len(agents)) as executor:
            future_to_agent = {
                executor.submit(agent.process, data): name 
                for name, (agent, data) in agents.items()
            }
            
            for future in as_completed(future_to_agent):
                agent_name = future_to_agent[future]
                try:
                    result = future.result()
                    results[agent_name] = result
                    self.logger.info(f"Agent {agent_name} completed successfully")
                except Exception as e:
                    results[agent_name] = {'status': 'failed', 'error': str(e)}
                    self.logger.error(f"Agent {agent_name} failed: {e}")
        
        return results

    def generate_workflow_summary_with_llm(self, results: Dict[str, Any]) -> str:
        """Generate a human-like workflow summary using LLM."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.generate_workflow_summary(results)
        
        try:
            # Prepare context for LLM
            context = {
                'stages_completed': self.get_completed_stages(),
                'overall_progress': self.overall_progress,
                'results_summary': self.summarize_results(results),
                'performance_metrics': self.calculate_performance_metrics(results)
            }
            
            prompt = f"""You are an expert project manager and data scientist. Generate a comprehensive, human-like summary of the ML analysis workflow that was just completed.

**Workflow Context:**
- Stages Completed: {context['stages_completed']}
- Overall Progress: {context['overall_progress']:.1f}%
- Performance Metrics: {context['performance_metrics']}

**Results Summary:**
{context['results_summary']}

**Task:** Write a professional, conversational summary that:
1. Explains what was accomplished in human terms
2. Highlights key achievements and insights
3. Mentions any challenges or optimizations made
4. Provides context about the business value
5. Sounds like it was written by a knowledgeable human analyst

Write in a professional but conversational tone, as if explaining to a business stakeholder."""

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
                return self.generate_workflow_summary(results)
                
        except Exception as e:
            self.logger.error(f"LLM summary generation failed: {e}")
            return self.generate_workflow_summary(results)

    def optimize_workflow_with_llm(self, current_performance: Dict[str, Any]) -> Dict[str, Any]:
        """Use LLM to optimize workflow based on current performance."""
        if not self.bedrock_client or not self.claude_model_id:
            return self.optimize_workflow(current_performance)
        
        try:
            prompt = f"""You are an expert workflow optimization specialist. Analyze the current ML analysis workflow performance and suggest intelligent optimizations.

**Current Performance:**
{json.dumps(current_performance, indent=2)}

**Task:** Provide specific, actionable recommendations for:
1. Workflow stage optimization
2. Resource allocation improvements
3. Parallel processing opportunities
4. Performance bottlenecks to address
5. Quality improvements

Format your response as a JSON object with the following structure:
{{
    "optimizations": [
        {{
            "stage": "stage_name",
            "recommendation": "specific recommendation",
            "expected_impact": "high/medium/low",
            "implementation_effort": "high/medium/low"
        }}
    ],
    "priority_order": ["stage1", "stage2", ...],
    "estimated_improvement": "percentage improvement expected"
}}"""

            messages_request = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 600,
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
                    return self.optimize_workflow(current_performance)
            else:
                return self.optimize_workflow(current_performance)
                
        except Exception as e:
            self.logger.error(f"LLM workflow optimization failed: {e}")
            return self.optimize_workflow(current_performance)

    def explain_stage_decision_with_llm(self, stage_name: str, decision: str, context: Dict[str, Any]) -> str:
        """Use LLM to explain workflow stage decisions in human terms."""
        if not self.bedrock_client or not self.claude_model_id:
            return f"Stage {stage_name}: {decision}"
        
        try:
            prompt = f"""You are an expert workflow coordinator. Explain the decision made for a workflow stage in clear, human terms.

**Stage:** {stage_name}
**Decision:** {decision}
**Context:** {json.dumps(context, indent=2)}

**Task:** Write a brief, conversational explanation that:
1. Explains why this decision was made
2. Provides context about the impact
3. Sounds like it was written by a human coordinator
4. Is professional but approachable

Keep it concise (2-3 sentences) and focus on the business logic."""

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
                return f"Stage {stage_name}: {decision}"
                
        except Exception as e:
            self.logger.error(f"LLM stage explanation failed: {e}")
            return f"Stage {stage_name}: {decision}"

    def get_completed_stages(self) -> List[str]:
        """Get list of completed stages."""
        return [stage for stage, info in self.workflow_stages.items() 
                if info['status'] == 'completed']

    def summarize_results(self, results: Dict[str, Any]) -> str:
        """Summarize workflow results for LLM context."""
        summary = []
        for stage, result in results.items():
            if result.get('status') == 'completed':
                summary.append(f"- {stage}: {result.get('message', 'Completed successfully')}")
        return "\n".join(summary) if summary else "No results available"

    def calculate_performance_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate performance metrics for LLM context."""
        total_duration = sum(result.get('duration', 0) for result in results.values())
        success_count = sum(1 for result in results.values() if result.get('status') == 'completed')
        total_count = len(results)
        
        return {
            'total_duration': total_duration,
            'success_rate': success_count / total_count if total_count > 0 else 0,
            'stages_completed': success_count,
            'total_stages': total_count
        }

    def generate_workflow_summary(self, results: Dict[str, Any]) -> str:
        """Fallback method for workflow summary without LLM."""
        completed = self.get_completed_stages()
        return f"Workflow completed with {len(completed)} stages: {', '.join(completed)}"

    def optimize_workflow(self, current_performance: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback method for workflow optimization without LLM."""
        return {
            "optimizations": [],
            "priority_order": [],
            "estimated_improvement": "0%"
        }
