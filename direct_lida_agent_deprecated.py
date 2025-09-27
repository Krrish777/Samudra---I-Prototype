"""
Direct LIDA Integration - No Agno dependency
Simple trigger-based visualization generation using HuggingFace models
"""

import os
import glob
import pandas as pd
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

try:
    from lida import Manager
    from llmx import llm
    from lida.datamodel import Goal, Summary, TextGenerationConfig
    LIDA_AVAILABLE = True
    print("✅ LIDA and llmx available")
except ImportError as e:
    LIDA_AVAILABLE = False
    print(f"❌ LIDA integration not available: {e}")
    print("Install with: pip install lida llmx")

class DirectLidaAgent:
    """
    Direct LIDA visualization agent without Agno dependency
    Triggers on visualization keywords and uses HuggingFace models via llmx
    """
    
    def __init__(self, data_directory: str = "data"):
        self.data_directory = data_directory
        self.lida_manager = None
        self.available_datasets = []
        self.last_summary = None
        
        if LIDA_AVAILABLE:
            self._initialize_lida()
            self._scan_available_data()
        else:
            print("⚠️ LIDA not available - visualization features disabled")
    
    def _initialize_lida(self):
        """Initialize LIDA Manager with HuggingFace models"""
        api_key = os.getenv("HUGGING_FACE_API_KEY") or os.getenv("HF_TOKEN")
        
        # HuggingFace models to try (in order of preference)
        hf_models = [
            "openai-community/gpt2",  # Most reliable
            "microsoft/DialoGPT-small",  # Smaller, more stable
            "google/flan-t5-small",  # Instruction following
            "google/flan-t5-base"
        ]
        
        for model_name in hf_models:
            try:
                print(f"🔄 Trying LIDA with HF model: {model_name}")
                
                # Use llmx as LIDA's text generation interface
                if api_key:
                    text_gen = llm(
                        provider="hf",
                        model=model_name,
                        api_key=api_key,
                        device_map="cpu",  # Use CPU to avoid memory issues
                        max_tokens=512
                    )
                else:
                    text_gen = llm(
                        provider="hf",
                        model=model_name,
                        device_map="cpu",  # Use CPU to avoid memory issues
                        max_tokens=512
                    )
                
                self.lida_manager = Manager(text_gen=text_gen)
                print(f"✅ LIDA initialized with {model_name}")
                return
                
            except Exception as e:
                print(f"❌ Failed with {model_name}: {str(e)}")
                continue
        
        # Try OpenAI as fallback
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            try:
                print("🔄 Trying LIDA with OpenAI...")
                text_gen = llm(provider="openai", api_key=openai_key)
                self.lida_manager = Manager(text_gen=text_gen)
                print("✅ LIDA initialized with OpenAI")
                return
            except Exception as e:
                print(f"❌ OpenAI failed: {str(e)}")
        
        print("⚠️ Could not initialize LIDA with any model")
    
    def _scan_available_data(self):
        """Scan data directory for CSV files"""
        if not os.path.exists(self.data_directory):
            print(f"Data directory {self.data_directory} not found")
            return
        
        csv_files = glob.glob(os.path.join(self.data_directory, "**", "*.csv"), recursive=True)
        
        self.available_datasets = []
        for file_path in csv_files:
            try:
                # Get basic info about each dataset
                df = pd.read_csv(file_path, nrows=3)  # Just read first 3 rows for speed
                dataset_info = {
                    'path': file_path,
                    'name': os.path.basename(file_path),
                    'shape': (len(pd.read_csv(file_path)), len(df.columns)),
                    'columns': list(df.columns)[:10],  # First 10 columns
                    'size_mb': os.path.getsize(file_path) / (1024 * 1024)
                }
                self.available_datasets.append(dataset_info)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
        
        print(f"📊 Found {len(self.available_datasets)} datasets")
    
    def detect_visualization_request(self, message: str) -> bool:
        """Detect if message contains visualization keywords"""
        viz_keywords = [
            'visualize', 'visualise', 'plot', 'chart', 'graph', 'show', 'display',
            'trends', 'pattern', 'distribution', 'correlation', 'scatter',
            'histogram', 'bar chart', 'line plot', 'heatmap', 'boxplot', 
            'visual', 'diagram', 'figure'
        ]
        
        message_lower = message.lower()
        return any(keyword in message_lower for keyword in viz_keywords)
    
    def process_visualization_request(self, message: str) -> Dict[str, Any]:
        """Process visualization request using LIDA"""
        if not LIDA_AVAILABLE or not self.lida_manager:
            return {
                'success': False,
                'error': 'LIDA not available',
                'response': 'Visualization engine is not available. Please check LIDA installation.',
                'charts': []
            }
        
        try:
            # Find best dataset for the request
            dataset = self._select_best_dataset(message)
            if not dataset:
                return {
                    'success': False,
                    'error': 'No suitable dataset found',
                    'response': 'No datasets available for visualization.',
                    'charts': []
                }
            
            print(f"📊 Using dataset: {dataset['name']}")
            
            # Generate data summary with LIDA
            summary = self.lida_manager.summarize(dataset['path'])
            if not summary:
                return {
                    'success': False,
                    'error': 'Failed to summarize data',
                    'response': f'Could not analyze dataset {dataset["name"]}.',
                    'charts': []
                }
            
            self.last_summary = summary
            
            # Generate visualization goals based on the request
            goals = self.lida_manager.goals(
                summary, 
                n=2, 
                persona="data analyst interested in marine research"
            )
            
            if not goals:
                # Create a simple goal from the message
                from lida.datamodel import Goal
                goals = [Goal(
                    question=message,
                    visualization=f"Create a visualization for: {message}",
                    rationale="User requested visualization"
                )]
            
            # Generate visualizations
            charts = []
            for goal in goals[:2]:  # Limit to 2 charts
                try:
                    chart_results = self.lida_manager.visualize(
                        summary=summary,
                        goal=goal,
                        library="matplotlib"
                    )
                    charts.extend(chart_results)
                except Exception as e:
                    print(f"Error generating chart for goal: {e}")
                    continue
            
            if charts:
                return {
                    'success': True,
                    'response': f'Generated {len(charts)} visualizations from {dataset["name"]}',
                    'charts': charts,
                    'dataset_used': dataset['name'],
                    'summary': str(summary) if summary else None
                }
            else:
                return {
                    'success': False,
                    'error': 'No charts generated',
                    'response': 'LIDA could not generate visualizations for this request.',
                    'charts': []
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'response': f'Error processing visualization request: {str(e)}',
                'charts': []
            }
    
    def _select_best_dataset(self, message: str) -> Optional[Dict]:
        """Select the best dataset based on the message content"""
        if not self.available_datasets:
            return None
        
        message_lower = message.lower()
        
        # Score datasets based on relevance to the message
        scored_datasets = []
        for dataset in self.available_datasets:
            score = 0
            dataset_name_lower = dataset['name'].lower()
            
            # Check for marine/ocean keywords
            marine_keywords = ['argo', 'ocean', 'marine', 'temp', 'sal', 'depth', 'pressure']
            for keyword in marine_keywords:
                if keyword in message_lower and keyword in dataset_name_lower:
                    score += 10
            
            # Check column name relevance
            for col in dataset['columns']:
                col_lower = col.lower()
                if any(term in message_lower for term in col_lower.split('_')):
                    score += 5
            
            # Prefer smaller datasets for faster processing
            if dataset['size_mb'] < 5:
                score += 2
            
            scored_datasets.append((dataset, score))
        
        # Sort by score and return the best one
        scored_datasets.sort(key=lambda x: x[1], reverse=True)
        
        if scored_datasets[0][1] > 0:
            return scored_datasets[0][0]
        else:
            # If no good match, return the first/smallest dataset
            return min(self.available_datasets, key=lambda x: x['size_mb'])
    
    def get_dataset_info(self) -> List[Dict]:
        """Get information about available datasets"""
        return self.available_datasets
    
    def explain_chart(self, chart_code: str) -> str:
        """Generate explanation for a chart"""
        if not self.lida_manager or not self.last_summary:
            return "Chart explanation not available."
        
        try:
            explanations = self.lida_manager.explain(
                code=chart_code,
                summary=self.last_summary
            )
            if explanations:
                return explanations[0].get('explanation', 'No explanation available')
        except Exception as e:
            print(f"Error generating explanation: {e}")
        
        return "Could not generate explanation for this chart."

# Factory function
def create_direct_lida_agent(data_directory: str = "data") -> Optional[DirectLidaAgent]:
    """Create and return a direct LIDA agent"""
    try:
        agent = DirectLidaAgent(data_directory)
        return agent
    except Exception as e:
        print(f"❌ Failed to create Direct LIDA Agent: {e}")
        return None

if __name__ == "__main__":
    # Test the direct agent
    agent = create_direct_lida_agent()
    if agent:
        print("Testing visualization request:")
        result = agent.process_visualization_request("show me temperature trends in the data")
        print(f"Result: {result}")