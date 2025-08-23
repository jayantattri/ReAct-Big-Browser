# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Ollama provider for local model integration.

This module provides comprehensive Ollama integration for running local reasoning models
with the hybrid autonomous browser system.
"""

import asyncio
import json
import logging
import requests
from typing import Dict, Any, List, Optional, Union, AsyncIterator
from dataclasses import dataclass
from pathlib import Path

try:
    from langchain_ollama import ChatOllama
    OLLAMA_AVAILABLE = True
except ImportError:
    try:
        from langchain_community.llms import Ollama
        from langchain_community.chat_models import ChatOllama
        OLLAMA_AVAILABLE = True
    except ImportError:
        OLLAMA_AVAILABLE = False

from langchain.schema import BaseMessage, HumanMessage, AIMessage

from .hybrid_config import ModelConfig, ModelProvider


@dataclass
class OllamaModelInfo:
    """Information about an Ollama model."""
    name: str
    size: int
    digest: str
    modified_at: str
    details: Dict[str, Any]
    
    @property 
    def size_gb(self) -> float:
        """Get model size in GB."""
        return self.size / (1024 ** 3)
    
    @property
    def family(self) -> str:
        """Get model family (llama, mistral, etc.)."""
        return self.name.split(':')[0] if ':' in self.name else self.name


class OllamaManager:
    """Manager for Ollama operations and model management."""
    
    def __init__(self, host: str = "http://localhost:11434"):
        """Initialize Ollama manager.
        
        Args:
            host: Ollama server host URL
        """
        self.host = host.rstrip('/')
        self.logger = self._setup_logging()
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for Ollama manager."""
        logger = logging.getLogger("ollama_manager")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def is_available(self) -> bool:
        """Check if Ollama server is available.
        
        Returns:
            True if Ollama is running and accessible
        """
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except Exception as e:
            self.logger.debug(f"Ollama not available: {e}")
            return False
    
    def list_models(self) -> List[OllamaModelInfo]:
        """List all available models.
        
        Returns:
            List of model information
        """
        try:
            response = requests.get(f"{self.host}/api/tags")
            response.raise_for_status()
            
            data = response.json()
            models = []
            
            for model_data in data.get('models', []):
                model = OllamaModelInfo(
                    name=model_data['name'],
                    size=model_data['size'],
                    digest=model_data['digest'],
                    modified_at=model_data['modified_at'],
                    details=model_data.get('details', {})
                )
                models.append(model)
            
            return models
            
        except Exception as e:
            self.logger.error(f"Error listing models: {e}")
            return []
    
    def pull_model(self, model_name: str, stream: bool = True) -> bool:
        """Pull a model from Ollama registry.
        
        Args:
            model_name: Name of the model to pull
            stream: Whether to stream the download progress
            
        Returns:
            True if successful
        """
        try:
            self.logger.info(f"Pulling model: {model_name}")
            
            data = {"name": model_name}
            response = requests.post(
                f"{self.host}/api/pull",
                json=data,
                stream=stream,
                timeout=300  # 5 minutes for model download
            )
            
            if stream:
                for line in response.iter_lines():
                    if line:
                        try:
                            progress = json.loads(line)
                            if 'status' in progress:
                                self.logger.info(f"Pull progress: {progress['status']}")
                                if 'completed' in progress and 'total' in progress:
                                    percent = (progress['completed'] / progress['total']) * 100
                                    self.logger.info(f"Download: {percent:.1f}%")
                        except json.JSONDecodeError:
                            continue
            
            self.logger.info(f"Successfully pulled model: {model_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error pulling model {model_name}: {e}")
            return False
    
    def delete_model(self, model_name: str) -> bool:
        """Delete a model from local storage.
        
        Args:
            model_name: Name of the model to delete
            
        Returns:
            True if successful
        """
        try:
            data = {"name": model_name}
            response = requests.delete(f"{self.host}/api/delete", json=data)
            response.raise_for_status()
            
            self.logger.info(f"Successfully deleted model: {model_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error deleting model {model_name}: {e}")
            return False
    
    def show_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model information dictionary
        """
        try:
            data = {"name": model_name}
            response = requests.post(f"{self.host}/api/show", json=data)
            response.raise_for_status()
            
            return response.json()
            
        except Exception as e:
            self.logger.error(f"Error getting model info for {model_name}: {e}")
            return None
    
    def check_model_exists(self, model_name: str) -> bool:
        """Check if a model exists locally.
        
        Args:
            model_name: Name of the model to check
            
        Returns:
            True if model exists
        """
        models = self.list_models()
        return any(model.name == model_name for model in models)
    
    def get_recommended_models(self) -> List[str]:
        """Get recommended models for browser automation.
        
        Returns:
            List of recommended model names
        """
        return [
            "llama3.1:8b",      # Good balance of speed and capability
            "mistral:7b",       # Fast and efficient
            "qwen2.5:14b",      # Good reasoning capabilities
            "codellama:13b",    # Good for technical tasks
            "llama3.1:70b",     # High capability (requires more resources)
            "llava:13b"         # Vision capabilities
        ]
    
    def auto_pull_recommended(self, max_size_gb: float = 10.0) -> List[str]:
        """Automatically pull recommended models under size limit.
        
        Args:
            max_size_gb: Maximum model size in GB
            
        Returns:
            List of successfully pulled models
        """
        recommended = self.get_recommended_models()
        pulled_models = []
        
        for model_name in recommended:
            # Estimate model sizes (approximate)
            estimated_sizes = {
                "llama3.1:8b": 4.7,
                "mistral:7b": 4.1,
                "qwen2.5:14b": 8.7,
                "codellama:13b": 7.3,
                "llama3.1:70b": 40.0,
                "llava:13b": 7.7
            }
            
            estimated_size = estimated_sizes.get(model_name, 5.0)
            
            if estimated_size <= max_size_gb:
                if not self.check_model_exists(model_name):
                    self.logger.info(f"Auto-pulling recommended model: {model_name}")
                    if self.pull_model(model_name):
                        pulled_models.append(model_name)
                else:
                    self.logger.info(f"Model already exists: {model_name}")
                    pulled_models.append(model_name)
            else:
                self.logger.info(f"Skipping {model_name} (too large: {estimated_size}GB)")
        
        return pulled_models
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get Ollama system information.
        
        Returns:
            System information dictionary
        """
        try:
            # Get version info
            response = requests.get(f"{self.host}/api/version")
            version_info = response.json() if response.status_code == 200 else {}
            
            # Get loaded models (if any)
            models = self.list_models()
            
            return {
                "ollama_available": self.is_available(),
                "host": self.host,
                "version": version_info.get("version", "unknown"),
                "total_models": len(models),
                "models": [{"name": m.name, "size_gb": m.size_gb} for m in models],
                "langchain_ollama_available": OLLAMA_AVAILABLE
            }
            
        except Exception as e:
            self.logger.error(f"Error getting system info: {e}")
            return {
                "ollama_available": False,
                "error": str(e)
            }


class OllamaProvider:
    """Provider for Ollama model integration with LangChain."""
    
    def __init__(self, config: ModelConfig):
        """Initialize Ollama provider.
        
        Args:
            config: Model configuration
        """
        self.config = config
        self.manager = OllamaManager(config.ollama_host)
        self.logger = logging.getLogger("ollama_provider")
        
        if not OLLAMA_AVAILABLE:
            raise ImportError(
                "Ollama integration requires langchain-ollama or langchain-community. "
                "Install with: pip install langchain-ollama"
            )
    
    def create_chat_model(self) -> ChatOllama:
        """Create a ChatOllama instance with configuration.
        
        Returns:
            Configured ChatOllama model
        """
        # Prepare Ollama-specific parameters
        ollama_params = {
            "model": self.config.model_name,
            "base_url": self.config.ollama_host,
            "temperature": self.config.ollama_temperature or self.config.temperature,
            "num_predict": self.config.ollama_num_predict,
            "num_ctx": self.config.ollama_num_ctx,
            "top_k": self.config.ollama_top_k,
            "top_p": self.config.ollama_top_p,
            "repeat_penalty": self.config.ollama_repeat_penalty,
            "stop": self.config.ollama_stop,
            "keep_alive": self.config.keep_alive
        }
        
        # Add seed if specified
        if self.config.ollama_seed is not None:
            ollama_params["seed"] = self.config.ollama_seed
        
        # Filter out None values
        ollama_params = {k: v for k, v in ollama_params.items() if v is not None}
        
        try:
            chat_model = ChatOllama(**ollama_params)
            
            self.logger.info(f"Created Ollama chat model: {self.config.model_name}")
            return chat_model
            
        except Exception as e:
            self.logger.error(f"Error creating Ollama chat model: {e}")
            raise
    
    def verify_model_available(self) -> bool:
        """Verify that the configured model is available.
        
        Returns:
            True if model is available
        """
        if not self.manager.is_available():
            self.logger.error("Ollama server is not available")
            return False
        
        if not self.manager.check_model_exists(self.config.model_name):
            self.logger.warning(f"Model {self.config.model_name} not found locally")
            
            # Offer to pull the model
            self.logger.info(f"Attempting to pull model: {self.config.model_name}")
            if self.manager.pull_model(self.config.model_name):
                self.logger.info("Model pulled successfully")
                return True
            else:
                self.logger.error("Failed to pull model")
                return False
        
        return True
    
    def get_model_capabilities(self) -> Dict[str, Any]:
        """Get capabilities of the current model.
        
        Returns:
            Dictionary of model capabilities
        """
        model_info = self.manager.show_model_info(self.config.model_name)
        
        capabilities = {
            "reasoning": True,  # Most models have basic reasoning
            "tool_use": self.config.supports_tools,
            "vision": self.config.supports_vision,
            "context_length": self.config.context_window,
            "streaming": self.config.streaming,
            "local": True
        }
        
        # Enhance based on model family
        model_family = self.config.model_name.split(':')[0].lower()
        
        if "llava" in model_family:
            capabilities["vision"] = True
        elif "codellama" in model_family:
            capabilities["code_generation"] = True
            capabilities["reasoning"] = True
        elif "llama" in model_family:
            capabilities["reasoning"] = True
            capabilities["instruction_following"] = True
        
        if model_info:
            capabilities["model_info"] = model_info
        
        return capabilities
    
    async def test_model(self) -> Dict[str, Any]:
        """Test the model with a simple request.
        
        Returns:
            Test results
        """
        try:
            chat_model = self.create_chat_model()
            
            test_message = "Hello! Please respond with 'Test successful' to confirm you're working."
            
            start_time = asyncio.get_event_loop().time()
            response = await chat_model.ainvoke([HumanMessage(content=test_message)])
            end_time = asyncio.get_event_loop().time()
            
            response_time = end_time - start_time
            response_text = response.content if hasattr(response, 'content') else str(response)
            
            success = "test successful" in response_text.lower()
            
            return {
                "success": success,
                "response": response_text,
                "response_time": response_time,
                "model": self.config.model_name,
                "capabilities": self.get_model_capabilities()
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "model": self.config.model_name
            }


def create_ollama_model(model_name: str, host: str = "http://localhost:11434") -> Optional[ChatOllama]:
    """Quick helper to create an Ollama model.
    
    Args:
        model_name: Name of the Ollama model
        host: Ollama server host
        
    Returns:
        ChatOllama instance or None if failed
    """
    try:
        config = ModelConfig(
            provider=ModelProvider.OLLAMA,
            model_name=model_name,
            ollama_host=host
        )
        
        provider = OllamaProvider(config)
        
        if provider.verify_model_available():
            return provider.create_chat_model()
        else:
            return None
            
    except Exception as e:
        logging.error(f"Error creating Ollama model {model_name}: {e}")
        return None


def setup_ollama_environment() -> Dict[str, Any]:
    """Setup and validate Ollama environment.
    
    Returns:
        Environment setup results
    """
    manager = OllamaManager()
    
    setup_results = {
        "ollama_available": manager.is_available(),
        "langchain_integration": OLLAMA_AVAILABLE,
        "system_info": manager.get_system_info(),
        "recommended_models": manager.get_recommended_models(),
        "setup_status": "unknown"
    }
    
    if not setup_results["ollama_available"]:
        setup_results["setup_status"] = "ollama_not_running"
        setup_results["message"] = (
            "Ollama is not running. Please install and start Ollama:\n"
            "1. Install from https://ollama.ai\n"
            "2. Start with: ollama serve\n"
            "3. Pull models with: ollama pull <model_name>"
        )
    elif not setup_results["langchain_integration"]:
        setup_results["setup_status"] = "missing_dependencies"
        setup_results["message"] = (
            "Missing LangChain Ollama integration. Install with:\n"
            "pip install langchain-ollama"
        )
    else:
        models = manager.list_models()
        if not models:
            setup_results["setup_status"] = "no_models"
            setup_results["message"] = (
                "No models found. Pull a recommended model:\n"
                "ollama pull llama3.1:8b"
            )
        else:
            setup_results["setup_status"] = "ready"
            setup_results["message"] = f"Ready! Found {len(models)} models available."
            setup_results["available_models"] = [m.name for m in models]
    
    return setup_results


# Utility functions for easy model management
def list_available_models() -> List[str]:
    """List all locally available Ollama models."""
    manager = OllamaManager()
    models = manager.list_models()
    return [model.name for model in models]


def pull_model_if_needed(model_name: str) -> bool:
    """Pull model if it doesn't exist locally."""
    manager = OllamaManager()
    if not manager.check_model_exists(model_name):
        return manager.pull_model(model_name)
    return True


def get_best_available_model() -> Optional[str]:
    """Get the best available local model for browser automation."""
    manager = OllamaManager()
    available_models = [m.name for m in manager.list_models()]
    
    # Priority order for browser automation
    preferred_models = [
        "qwen2.5:14b",      # Best reasoning
        "llama3.1:8b",      # Good balance
        "mistral:7b",       # Fast
        "codellama:13b",    # Good for technical tasks
    ]
    
    for model in preferred_models:
        if model in available_models:
            return model
    
    # Return any available model
    return available_models[0] if available_models else None
