"""
Google Imagen (Banana) Integration Agent
Generates matplotlib-style data visualizations using Google's Gemini image generation model
"""

import logging
import os
import json
import base64
import asyncio
from typing import Dict, List, Any, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime
from io import BytesIO
from PIL import Image
import aiohttp
import aiofiles
import google.generativeai as genai

# Configure logging
logger = logging.getLogger(__name__)

class GoogleImagenAgent:
    """
    Google Imagen agent for generating data visualizations from CSV datasets.
    
    This agent:
    1. Analyzes CSV data to understand structure and content
    2. Fetches relevant documentation for context
    3. Creates effective prompts for Imagen visualization generation
    4. Manages generated chart images and metadata
    """
    
    def __init__(self, data_directory: str = "data", output_directory: str = "generated_charts"):
        self.data_directory = Path(data_directory)
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(exist_ok=True)
        
        # Google Gemini API configuration
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_IMAGEN_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        
        # Configure Google Generative AI
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash-image-preview')
        
        # Alternative model for direct image generation
        self.image_model = 'imagen-3.0-generate-002'
        
        # API endpoints
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        
        # Dataset inventory
        self.datasets = self._inventory_datasets()
        
        logger.info(f"✅ Google Imagen Agent initialized")
        logger.info(f"📊 Found {len(self.datasets)} datasets")
        logger.info(f"💾 Output directory: {self.output_directory}")
        logger.info(f"🔑 API configured successfully")
        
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
    
    def create_visualization_prompt(self, analysis: Dict[str, Any], context_docs: List[str] = None) -> str:
        """Create an effective prompt for Google Imagen to generate data visualization."""
        # This is where the magic happens - converting data analysis into visual prompts
        
        base_prompt = "Create a professional, scientific data visualization chart showing "
        
        # Add visualization specifics based on analysis
        if analysis["visualization_type"] == "temperature_analysis":
            base_prompt += "ocean temperature data with depth profiles, "
            base_prompt += "using a color gradient from blue (cold) to red (warm), "
            
        elif analysis["visualization_type"] == "salinity_analysis":
            base_prompt += "ocean salinity measurements across different regions, "
            base_prompt += "with clear axis labels and scientific notation, "
            
        elif analysis["visualization_type"] == "depth_profile":
            base_prompt += "oceanographic depth profiles with pressure measurements, "
            base_prompt += "displaying depth on Y-axis (inverted) and values on X-axis, "
            
        elif analysis["visualization_type"] == "time_series":
            base_prompt += "temporal trends in oceanographic data over time, "
            base_prompt += "with clear date/time axis and trend lines, "
            
        # Add styling requirements
        base_prompt += "in the style of matplotlib with: "
        base_prompt += "- Clean white background "
        base_prompt += "- Professional grid lines "
        base_prompt += "- Clear axis labels and titles "
        base_prompt += "- Scientific color scheme "
        base_prompt += "- Legend if multiple data series "
        base_prompt += "- Publication-quality appearance"
        
        # Add context from documentation if available
        if context_docs:
            base_prompt += f" Context: {' '.join(context_docs[:2])}"  # Limit context length
            
        return base_prompt
    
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
        
        # Add styling requirements
        base_prompt += "Style requirements: "
        base_prompt += "- Matplotlib/scientific publication quality "
        base_prompt += "- Clean white background with professional grid lines "
        base_prompt += "- Clear axis labels with units (°C, PSU, dbar, etc.) "
        base_prompt += "- Scientific color schemes (viridis, plasma, or ocean-appropriate) "
        base_prompt += "- Legend if multiple data series "
        base_prompt += "- Title describing the data and source "
        base_prompt += "- Professional typography suitable for research publications"
        
        # Add context from documentation if available
        if context_docs:
            base_prompt += f" Additional context: {' '.join(context_docs[:2])}"
            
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
            
            # Generate image using Google Gemini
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
        Generate visualization image using Google Gemini image generation API.
        
        Args:
            prompt: Text description for image generation
            analysis: Analysis results from request processing

        Returns:
            List of generated image information
        """
        generated_images = []
        
        try:
            logger.info(f"🎨 Generating visualization with prompt: {prompt[:100]}...")
            
            # Method 1: Try using Gemini 2.5 Flash Image model for text-to-image
            try:
                response = await self._generate_with_gemini_flash(prompt)
                if response:
                    generated_images.extend(response)
                    logger.info(f"✅ Successfully generated {len(response)} image(s) with Gemini Flash")
            except Exception as e:
                logger.warning(f"Gemini Flash generation failed: {e}")
            
            # Method 2: Fallback to OpenAI-compatible API if Gemini Flash fails
            if not generated_images:
                try:
                    response = await self._generate_with_openai_api(prompt)
                    if response:
                        generated_images.extend(response)
                        logger.info(f"✅ Successfully generated {len(response)} image(s) with OpenAI API")
                except Exception as e:
                    logger.warning(f"OpenAI API generation failed: {e}")
            
            if generated_images:
                logger.info(f"✅ Total generated images: {len(generated_images)}")
            else:
                logger.error("❌ Failed to generate any visualizations with both API methods")
                
        except Exception as e:
            logger.error(f"Image generation failed: {e}")
        
        return generated_images
    
    async def _generate_with_gemini_flash(self, prompt: str) -> List[Dict[str, Any]]:
        """
        Generate image using Gemini 2.5 Flash Image model.
        """
        try:
            # Configure generation parameters
            generation_config = {
                "temperature": 0.4,
                "top_p": 1.0,
                "top_k": 32,
                "max_output_tokens": 8192,
                "response_mime_type": "text/plain"
            }
            
            # Generate content
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            images = []
            if response.candidates:
                for candidate in response.candidates:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            # Save the generated image
                            image_data = part.inline_data.data
                            image_info = await self._save_generated_image(
                                image_data, 
                                prompt, 
                                "gemini_flash"
                            )
                            images.append(image_info)
                        elif hasattr(part, 'text') and part.text:
                            logger.info(f"Generated text response: {part.text}")
            
            return images
            
        except Exception as e:
            logger.error(f"Gemini Flash generation error: {e}")
            raise
    
    async def _generate_with_openai_api(self, prompt: str) -> List[Dict[str, Any]]:
        """
        Generate image using OpenAI-compatible API endpoint.
        """
        try:
            url = f"{self.base_url}/openai/images/generations"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            payload = {
                "model": self.image_model,
                "prompt": prompt,
                "response_format": "b64_json",
                "n": 1,
                "size": "1024x1024"
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=headers, json=payload) as response:
                    if response.status == 200:
                        data = await response.json()
                        images = []
                        
                        for image_data in data.get('data', []):
                            if 'b64_json' in image_data:
                                image_info = await self._save_generated_image(
                                    image_data['b64_json'],
                                    prompt,
                                    "openai_api"
                                )
                                images.append(image_info)
                        
                        return images
                    else:
                        error_text = await response.text()
                        logger.error(f"API request failed: {response.status} - {error_text}")
                        raise Exception(f"API request failed: {response.status}")
                        
        except Exception as e:
            logger.error(f"OpenAI API generation error: {e}")
            raise
    

    async def _save_generated_image(self, image_data: str, prompt: str, method: str) -> Dict[str, Any]:
        """
        Save generated image to disk and return metadata.
        
        Args:
            image_data: Base64 encoded image data
            prompt: Original prompt used for generation
            method: Generation method used
        
        Returns:
            Image metadata dictionary
        """
        try:
            # Decode base64 image data
            image_bytes = base64.b64decode(image_data)
            
            # Create PIL Image to validate and get info
            image = Image.open(BytesIO(image_bytes))
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"viz_{method}_{timestamp}.png"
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
                "format": image.format,
                "mode": image.mode,
                "file_size_bytes": len(image_bytes),
                "generation_method": method,
                "prompt": prompt[:200],  # Truncate long prompts
                "timestamp": timestamp,
                "created_at": datetime.now().isoformat()
            }
            
            logger.info(f"💾 Saved image: {filename} ({len(image_bytes)} bytes)")
            return image_info
            
        except Exception as e:
            logger.error(f"Failed to save image: {e}")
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


def create_google_imagen_agent(data_directory: str = "data") -> Optional[GoogleImagenAgent]:
    """Factory function to create and initialize the Google Imagen agent."""
    try:
        agent = GoogleImagenAgent(data_directory=data_directory)
        return agent
    except Exception as e:
        logger.error(f"Failed to create Google Imagen agent: {e}")
        return None


# Test the agent if run directly
async def test_agent():
    """Test function for the Google Imagen agent."""
    agent = create_google_imagen_agent()
    if agent:
        print("\n📊 Dataset Summary:")
        summary = agent.get_dataset_summary()
        print(json.dumps(summary, indent=2))
        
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