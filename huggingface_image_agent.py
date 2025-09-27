"""
HuggingFace Image Generation Agent
Uses open source models via HuggingFace Inference API for data visualization generation
"""

import logging
import os
import json
import base64
import asyncio
import aiohttp
import requests
from typing import Dict, List, Any, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime
from io import BytesIO
from PIL import Image
import aiofiles

# Configure logging
logger = logging.getLogger(__name__)

class HuggingFaceImageAgent:
    """
    HuggingFace-based image generation agent using open source models.
    
    This agent:
    1. Uses HuggingFace Inference API with open source models
    2. Supports multiple text-to-image models (FLUX, Stable Diffusion variants)
    3. Creates matplotlib-style data visualizations
    4. Provides fallback options when models are busy
    """
    
    def __init__(self, data_directory: str = "data", output_directory: str = "generated_charts"):
        self.data_directory = Path(data_directory)
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(exist_ok=True)
        
        # HuggingFace API configuration
        self.api_key = os.getenv("HUGGING_FACE_API_KEY") or os.getenv("HF_TOKEN")
        if not self.api_key:
            raise ValueError("HUGGING_FACE_API_KEY or HF_TOKEN environment variable is required")
        
        # API endpoints
        self.base_url = "https://api-inference.huggingface.co/models"
        
        # Available models (ordered by preference)
        self.models = [
            {
                "name": "black-forest-labs/FLUX.1-dev",
                "description": "FLUX.1 Development - High quality text-to-image",
                "type": "flux"
            },
            {
                "name": "black-forest-labs/FLUX.1-schnell", 
                "description": "FLUX.1 Schnell - Fast text-to-image generation",
                "type": "flux"
            },
            {
                "name": "stabilityai/stable-diffusion-xl-base-1.0",
                "description": "Stable Diffusion XL - High resolution images",
                "type": "sdxl"
            },
            {
                "name": "stabilityai/stable-diffusion-2-1",
                "description": "Stable Diffusion 2.1 - Reliable text-to-image",
                "type": "sd2"
            },
            {
                "name": "runwayml/stable-diffusion-v1-5",
                "description": "Stable Diffusion 1.5 - Classic model",
                "type": "sd15"
            }
        ]
        
        # Dataset inventory
        self.datasets = self._inventory_datasets()
        
        logger.info(f"✅ HuggingFace Image Agent initialized")
        logger.info(f"📊 Found {len(self.datasets)} datasets")
        logger.info(f"💾 Output directory: {self.output_directory}")
        logger.info(f"🤗 Available models: {len(self.models)}")
        
    def _inventory_datasets(self) -> Dict[str, Dict[str, Any]]:
        """Catalog all available CSV datasets and their metadata."""
        datasets = {}
        
        if not self.data_directory.exists():
            logger.warning(f"Data directory {self.data_directory} does not exist")
            return datasets
            
        # Scan all subdirectories for CSV files
        for csv_file in self.data_directory.rglob("*.csv"):
            try:
                # Get basic file info
                relative_path = csv_file.relative_to(self.data_directory)
                category = relative_path.parts[0] if len(relative_path.parts) > 1 else "root"
                
                # Read first few rows to understand structure
                sample_df = pd.read_csv(csv_file, nrows=5)
                
                datasets[str(relative_path)] = {
                    "full_path": str(csv_file),
                    "category": category,
                    "filename": csv_file.name,
                    "size_mb": csv_file.stat().st_size / (1024 * 1024),
                    "columns": list(sample_df.columns),
                    "column_count": len(sample_df.columns),
                    "sample_data": sample_df.to_dict('records')[:3],  # First 3 rows
                    "data_types": sample_df.dtypes.to_dict(),
                    "modified_date": datetime.fromtimestamp(csv_file.stat().st_mtime).isoformat()
                }
                
            except Exception as e:
                logger.warning(f"Failed to analyze {csv_file}: {e}")
                
        return datasets
    
    def detect_visualization_request(self, message: str) -> bool:
        """Detect if a user message is requesting data visualization."""
        visualization_keywords = [
            'chart', 'graph', 'plot', 'visualization', 'visualize', 'show me',
            'generate', 'create chart', 'draw', 'display', 'analysis',
            'trend', 'pattern', 'distribution', 'comparison', 'correlation'
        ]
        
        message_lower = message.lower()
        return any(keyword in message_lower for keyword in visualization_keywords)
    
    def analyze_request(self, message: str) -> Dict[str, Any]:
        """Analyze user request to determine what data and visualization type they want."""
        analysis = {
            "visualization_type": "unknown",
            "relevant_datasets": [],
            "data_columns": [],
            "time_period": None,
            "geographic_scope": None,
            "analysis_focus": []
        }
        
        message_lower = message.lower()
        
        # Determine visualization type
        if any(word in message_lower for word in ['temperature', 'temp', 'thermal']):
            analysis["visualization_type"] = "temperature_analysis"
            analysis["analysis_focus"].append("temperature")
            
        elif any(word in message_lower for word in ['salinity', 'salt', 'psal']):
            analysis["visualization_type"] = "salinity_analysis" 
            analysis["analysis_focus"].append("salinity")
            
        elif any(word in message_lower for word in ['pressure', 'depth', 'pres']):
            analysis["visualization_type"] = "depth_profile"
            analysis["analysis_focus"].append("pressure")
            
        elif any(word in message_lower for word in ['trend', 'time', 'temporal']):
            analysis["visualization_type"] = "time_series"
            
        elif any(word in message_lower for word in ['compare', 'comparison', 'vs']):
            analysis["visualization_type"] = "comparison"
            
        # Find relevant datasets
        for dataset_path, dataset_info in self.datasets.items():
            # Check if dataset columns match the analysis focus
            columns_lower = [col.lower() for col in dataset_info["columns"]]
            
            if any(focus in col for focus in analysis["analysis_focus"] for col in columns_lower):
                analysis["relevant_datasets"].append({
                    "path": dataset_path,
                    "category": dataset_info["category"],
                    "relevance_score": len([focus for focus in analysis["analysis_focus"] 
                                           if any(focus in col for col in columns_lower)])
                })
        
        # Sort datasets by relevance
        analysis["relevant_datasets"].sort(key=lambda x: x["relevance_score"], reverse=True)
        
        return analysis
    
    def create_visualization_prompt_from_rag(self, analysis: Dict[str, Any], rag_datasets: List[Dict], context_docs: List[str] = None) -> str:
        """Create visualization prompt using RAG-provided datasets and analysis."""
        
        base_prompt = "Create a professional, scientific data visualization chart showing "
        
        # Add dataset context
        dataset_info = []
        for dataset in rag_datasets[:3]:  # Limit to top 3 datasets
            dataset_info.append(f"{dataset['category']} data from {dataset['filename']}")
        
        if dataset_info:
            base_prompt += f"oceanographic data from: {', '.join(dataset_info)}. "
        
        # Add visualization type specifics
        viz_type = analysis.get("visualization_type", "unknown")
        
        if viz_type == "temperature_analysis":
            base_prompt += "Display temperature data with depth profiles using a color gradient from blue (cold) to red (warm). "
            
        elif viz_type == "salinity_analysis":
            base_prompt += "Show salinity measurements across different regions with clear scientific notation. "
            
        elif viz_type == "depth_profile":
            base_prompt += "Create depth profiles with pressure measurements, depth on Y-axis (inverted) and values on X-axis. "
            
        elif viz_type == "time_series":
            base_prompt += "Display temporal trends over time with clear date/time axis and trend lines. "
            
        elif viz_type == "comparison":
            base_prompt += "Create comparative visualization showing differences between datasets or regions. "
            
        else:
            # Generic oceanographic visualization
            base_prompt += "oceanographic measurements with appropriate scientific visualization techniques. "
        
        # Add styling requirements for matplotlib-style charts
        base_prompt += "Style: Professional matplotlib/seaborn style with "
        base_prompt += "clean white background, scientific grid lines, "
        base_prompt += "clear axis labels with units (°C, PSU, dbar, etc.), "
        base_prompt += "ocean-appropriate color schemes (viridis, plasma, blues), "
        base_prompt += "legend if multiple data series, "
        base_prompt += "title describing the data and source, "
        base_prompt += "publication-quality typography. "
        base_prompt += "No cartoon or artistic elements, pure scientific data visualization."
        
        return base_prompt
    
    async def process_visualization_request(self, message: str, rag_sources: List[str] = None) -> Dict[str, Any]:
        """
        Main method to process visualization requests using RAG-provided sources.
        
        Args:
            message: User's visualization request
            rag_sources: List of dataset sources provided by RAG system
        """
        try:
            # Analyze the request to understand visualization type
            analysis = self.analyze_request(message)
            
            # Use RAG-provided sources instead of our own dataset matching
            if rag_sources:
                # Map RAG sources to our dataset inventory for additional metadata
                mapped_datasets = []
                for source in rag_sources:
                    # Try to find the source in our dataset inventory
                    for dataset_path, dataset_info in self.datasets.items():
                        if source in dataset_info["filename"] or dataset_info["filename"] in source:
                            mapped_datasets.append({
                                "path": dataset_path,
                                "filename": dataset_info["filename"],
                                "category": dataset_info["category"],
                                "columns": dataset_info["columns"],
                                "source": source
                            })
                            break
                    else:
                        # If not found in inventory, still include it
                        mapped_datasets.append({
                            "path": source,
                            "filename": source,
                            "category": "unknown",
                            "columns": [],
                            "source": source
                        })
                
                analysis["rag_provided_datasets"] = mapped_datasets
                logger.info(f"Using {len(mapped_datasets)} RAG-provided datasets for visualization")
            else:
                logger.warning("No RAG sources provided, cannot generate visualization")
                return {
                    "success": False,
                    "error": "No datasets provided by RAG system for visualization",
                    "analysis": analysis
                }
            
            # Create visualization prompt based on RAG sources and analysis
            prompt = self.create_visualization_prompt_from_rag(analysis, mapped_datasets)
            
            # Generate image using HuggingFace models
            generated_images = await self.generate_visualization_image(prompt, analysis)
            
            return {
                "success": True,
                "analysis": analysis,
                "prompt": prompt,
                "rag_sources": rag_sources,
                "datasets_used": [ds["path"] for ds in mapped_datasets],
                "generated_images": generated_images,
                "image_count": len(generated_images)
            }
            
        except Exception as e:
            logger.error(f"Visualization processing failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "analysis": {},
                "generated_images": []
            }
    
    async def generate_visualization_image(self, prompt: str, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate visualization image using HuggingFace Inference API.
        
        Args:
            prompt: Text description for image generation
            analysis: Analysis results from request processing

        Returns:
            List of generated image information
        """
        generated_images = []
        
        try:
            logger.info(f"🤗 Generating visualization with HuggingFace models...")
            logger.info(f"📝 Prompt: {prompt[:100]}...")
            
            # Try each model until one succeeds
            for model_info in self.models:
                try:
                    logger.info(f"🔄 Trying model: {model_info['name']}")
                    
                    response = await self._generate_with_hf_model(model_info["name"], prompt)
                    if response:
                        generated_images.append(response)
                        logger.info(f"✅ Success with {model_info['name']}")
                        break  # Stop after first successful generation
                        
                except Exception as e:
                    logger.warning(f"❌ Model {model_info['name']} failed: {e}")
                    continue
            
            if generated_images:
                logger.info(f"🎨 Generated {len(generated_images)} visualization(s)")
            else:
                logger.error("💥 All models failed to generate images")
                
        except Exception as e:
            logger.error(f"Image generation failed: {e}")
        
        return generated_images
    
    async def _generate_with_hf_model(self, model_name: str, prompt: str) -> Optional[Dict[str, Any]]:
        """
        Generate image using specific HuggingFace model.
        
        Args:
            model_name: HuggingFace model identifier
            prompt: Text prompt for image generation
            
        Returns:
            Image metadata dictionary or None if failed
        """
        try:
            url = f"{self.base_url}/{model_name}"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "inputs": prompt,
                "parameters": {
                    "guidance_scale": 7.5,
                    "num_inference_steps": 25,
                    "width": 1024,
                    "height": 768
                }
            }
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
                async with session.post(url, headers=headers, json=payload) as response:
                    if response.status == 200:
                        # Response should be image bytes
                        image_bytes = await response.read()
                        
                        # Save the generated image
                        image_info = await self._save_hf_generated_image(
                            image_bytes, 
                            prompt, 
                            model_name
                        )
                        return image_info
                        
                    elif response.status == 503:
                        # Model is loading, might work later
                        error_text = await response.text()
                        logger.warning(f"Model {model_name} is loading: {error_text}")
                        raise Exception(f"Model loading: {error_text}")
                        
                    else:
                        error_text = await response.text()
                        logger.error(f"API request failed: {response.status} - {error_text}")
                        raise Exception(f"API request failed: {response.status}")
                        
        except Exception as e:
            logger.error(f"HuggingFace model {model_name} generation error: {e}")
            raise
    
    async def _save_hf_generated_image(self, image_bytes: bytes, prompt: str, model_name: str) -> Dict[str, Any]:
        """
        Save HuggingFace generated image to disk and return metadata.
        
        Args:
            image_bytes: Raw image bytes
            prompt: Original prompt used for generation
            model_name: HuggingFace model name used
        
        Returns:
            Image metadata dictionary
        """
        try:
            # Create PIL Image to validate and get info
            image = Image.open(BytesIO(image_bytes))
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_short = model_name.split("/")[-1]  # Get model name without organization
            filename = f"hf_{model_short}_{timestamp}.png"
            filepath = self.output_directory / filename
            
            # Save image
            async with aiofiles.open(filepath, 'wb') as f:
                await f.write(image_bytes)
            
            # Create metadata
            image_info = {
                "filename": filename,
                "filepath": str(filepath),
                "url": f"/generated_charts/{filename}",  # Relative URL for web serving
                "size": image.size,
                "format": image.format or "PNG",
                "mode": image.mode,
                "file_size_bytes": len(image_bytes),
                "generation_method": "huggingface_api",
                "model_name": model_name,
                "model_short": model_short,
                "prompt": prompt[:200],  # Truncate long prompts
                "timestamp": timestamp,
                "created_at": datetime.now().isoformat()
            }
            
            logger.info(f"💾 Saved HF image: {filename} ({len(image_bytes)} bytes)")
            return image_info
            
        except Exception as e:
            logger.error(f"Failed to save HF image: {e}")
            raise
    
    def get_dataset_summary(self) -> Dict[str, Any]:
        """Get summary of all available datasets."""
        summary = {
            "total_datasets": len(self.datasets),
            "categories": {},
            "total_size_mb": 0,
            "column_types": set()
        }
        
        for dataset_info in self.datasets.values():
            category = dataset_info["category"]
            if category not in summary["categories"]:
                summary["categories"][category] = {
                    "count": 0,
                    "total_size_mb": 0,
                    "files": []
                }
            
            summary["categories"][category]["count"] += 1
            summary["categories"][category]["total_size_mb"] += dataset_info["size_mb"]
            summary["categories"][category]["files"].append(dataset_info["filename"])
            summary["total_size_mb"] += dataset_info["size_mb"]
            
            # Collect unique column types
            for col_type in dataset_info["data_types"].values():
                summary["column_types"].add(str(col_type))
        
        summary["column_types"] = list(summary["column_types"])
        return summary

    def get_model_status(self) -> List[Dict[str, Any]]:
        """Get status of available HuggingFace models."""
        return [
            {
                "name": model["name"],
                "description": model["description"],
                "type": model["type"],
                "url": f"{self.base_url}/{model['name']}"
            }
            for model in self.models
        ]


def create_huggingface_image_agent(data_directory: str = "data") -> Optional[HuggingFaceImageAgent]:
    """Factory function to create and initialize the HuggingFace image agent."""
    try:
        agent = HuggingFaceImageAgent(data_directory=data_directory)
        return agent
    except Exception as e:
        logger.error(f"Failed to create HuggingFace image agent: {e}")
        return None


# Test the agent if run directly
async def test_agent():
    """Test function for the HuggingFace image agent."""
    agent = create_huggingface_image_agent()
    if agent:
        print("\n📊 Dataset Summary:")
        summary = agent.get_dataset_summary()
        print(json.dumps(summary, indent=2))
        
        print("\n🤗 Available Models:")
        models = agent.get_model_status()
        for model in models:
            print(f"  - {model['name']}: {model['description']}")
        
        print("\n🔍 Testing visualization detection:")
        test_messages = [
            "Show me temperature trends",
            "Create a salinity comparison chart", 
            "What is the weather like?",  # Should not trigger
            "Generate depth profile visualization"
        ]
        
        for msg in test_messages:
            detected = agent.detect_visualization_request(msg)
            print(f"'{msg}' -> Visualization: {detected}")
            
            if detected:
                # Test with mock RAG sources
                mock_sources = ["argo_metadata_cleaned_20250923_111635.csv", "cleaned_1900122_000.csv"]
                result = await agent.process_visualization_request(msg, mock_sources)
                print(f"  Analysis: {result.get('analysis', {}).get('visualization_type', 'unknown')}")
                print(f"  Success: {result.get('success', False)}")
                print(f"  Generated Images: {len(result.get('generated_images', []))}")
                if result.get('error'):
                    print(f"  Error: {result['error']}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_agent())