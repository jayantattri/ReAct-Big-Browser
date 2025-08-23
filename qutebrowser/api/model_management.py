# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Model management utilities for hybrid autonomous browser.

This module provides utilities for managing both local and cloud models,
including setup, testing, and optimization.
"""

import asyncio
import time
import json
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

from .hybrid_config import ModelConfig, ModelProvider, HybridBrowserConfig
from .ollama_provider import OllamaManager, OllamaProvider, setup_ollama_environment


@dataclass
class ModelTestResult:
    """Result of model testing."""
    model_name: str
    provider: str
    success: bool
    response_time: float
    error_message: Optional[str] = None
    capabilities: Optional[Dict[str, Any]] = None


class ModelManager:
    """Comprehensive model management for hybrid browser."""
    
    def __init__(self):
        """Initialize model manager."""
        self.logger = self._setup_logging()
        self.ollama_manager = OllamaManager()
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for model manager."""
        logger = logging.getLogger("model_manager")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status for all model providers.
        
        Returns:
            System status dictionary
        """
        status = {
            "timestamp": time.time(),
            "providers": {}
        }
        
        # Check Ollama
        ollama_status = setup_ollama_environment()
        status["providers"]["ollama"] = ollama_status
        
        # Check cloud providers (basic connectivity)
        status["providers"]["anthropic"] = self._check_anthropic_status()
        status["providers"]["openai"] = self._check_openai_status()
        
        # Overall recommendations
        status["recommendations"] = self._generate_recommendations(status["providers"])
        
        return status
    
    def _check_anthropic_status(self) -> Dict[str, Any]:
        """Check Anthropic API status."""
        import os
        
        has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
        
        return {
            "available": has_key,
            "api_key_configured": has_key,
            "status": "ready" if has_key else "missing_api_key",
            "message": "Ready to use" if has_key else "Set ANTHROPIC_API_KEY environment variable"
        }
    
    def _check_openai_status(self) -> Dict[str, Any]:
        """Check OpenAI API status."""
        import os
        
        has_key = bool(os.getenv("OPENAI_API_KEY"))
        
        return {
            "available": has_key,
            "api_key_configured": has_key,
            "status": "ready" if has_key else "missing_api_key",
            "message": "Ready to use" if has_key else "Set OPENAI_API_KEY environment variable"
        }
    
    def _generate_recommendations(self, providers: Dict[str, Any]) -> List[str]:
        """Generate setup recommendations based on provider status.
        
        Args:
            providers: Provider status dictionary
            
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        ollama_status = providers.get("ollama", {})
        anthropic_status = providers.get("anthropic", {})
        openai_status = providers.get("openai", {})
        
        # Ollama recommendations
        if ollama_status.get("setup_status") == "ollama_not_running":
            recommendations.append(
                "🔧 Install Ollama for local models: https://ollama.ai"
            )
        elif ollama_status.get("setup_status") == "no_models":
            recommendations.append(
                "📥 Pull a local model: ollama pull llama3.1:8b"
            )
        elif ollama_status.get("setup_status") == "ready":
            recommendations.append(
                f"✅ Ollama ready with {len(ollama_status.get('available_models', []))} models"
            )
        
        # Cloud provider recommendations
        if not anthropic_status.get("available") and not openai_status.get("available"):
            recommendations.append(
                "🔑 Configure at least one cloud provider API key for fallback"
            )
        
        # Performance recommendations
        if ollama_status.get("ollama_available"):
            recommendations.append(
                "🚀 Use local models for privacy and reduced costs"
            )
        
        return recommendations
    
    async def test_all_available_models(self) -> List[ModelTestResult]:
        """Test all available models (local and cloud).
        
        Returns:
            List of test results
        """
        results = []
        
        # Test Ollama models
        if self.ollama_manager.is_available():
            ollama_models = self.ollama_manager.list_models()
            for model in ollama_models:
                result = await self._test_ollama_model(model.name)
                results.append(result)
        
        # Test cloud models (if configured)
        cloud_models = self._get_configured_cloud_models()
        for model_config in cloud_models:
            result = await self._test_cloud_model(model_config)
            results.append(result)
        
        return results
    
    async def _test_ollama_model(self, model_name: str) -> ModelTestResult:
        """Test an Ollama model.
        
        Args:
            model_name: Name of the Ollama model
            
        Returns:
            Test result
        """
        try:
            config = ModelConfig(
                provider=ModelProvider.OLLAMA,
                model_name=model_name,
                ollama_host=self.ollama_manager.host
            )
            
            provider = OllamaProvider(config)
            test_result = await provider.test_model()
            
            return ModelTestResult(
                model_name=model_name,
                provider="ollama",
                success=test_result["success"],
                response_time=test_result.get("response_time", 0.0),
                error_message=test_result.get("error"),
                capabilities=test_result.get("capabilities")
            )
            
        except Exception as e:
            return ModelTestResult(
                model_name=model_name,
                provider="ollama",
                success=False,
                response_time=0.0,
                error_message=str(e)
            )
    
    async def _test_cloud_model(self, config: ModelConfig) -> ModelTestResult:
        """Test a cloud model.
        
        Args:
            config: Model configuration
            
        Returns:
            Test result
        """
        try:
            from langchain_anthropic import ChatAnthropic
            from langchain_openai import ChatOpenAI
            from langchain.schema import HumanMessage
            
            # Create model based on provider
            if config.provider == ModelProvider.ANTHROPIC:
                model = ChatAnthropic(
                    model=config.model_name,
                    temperature=config.temperature,
                    max_tokens=1000
                )
            elif config.provider == ModelProvider.OPENAI:
                model = ChatOpenAI(
                    model=config.model_name,
                    temperature=config.temperature,
                    max_tokens=1000
                )
            else:
                raise ValueError(f"Unsupported cloud provider: {config.provider}")
            
            # Test with simple message
            test_message = "Hello! Please respond with 'Test successful' to confirm you're working."
            
            start_time = time.time()
            response = await model.ainvoke([HumanMessage(content=test_message)])
            end_time = time.time()
            
            response_time = end_time - start_time
            response_text = response.content if hasattr(response, 'content') else str(response)
            success = "test successful" in response_text.lower()
            
            return ModelTestResult(
                model_name=config.model_name,
                provider=config.provider.value,
                success=success,
                response_time=response_time,
                capabilities={
                    "cloud": True,
                    "reasoning": True,
                    "tool_use": config.supports_tools,
                    "vision": config.supports_vision
                }
            )
            
        except Exception as e:
            return ModelTestResult(
                model_name=config.model_name,
                provider=config.provider.value,
                success=False,
                response_time=0.0,
                error_message=str(e)
            )
    
    def _get_configured_cloud_models(self) -> List[ModelConfig]:
        """Get configured cloud models for testing.
        
        Returns:
            List of model configurations
        """
        import os
        
        models = []
        
        # Anthropic models
        if os.getenv("ANTHROPIC_API_KEY"):
            models.append(ModelConfig(
                provider=ModelProvider.ANTHROPIC,
                model_name="claude-3-5-sonnet-20241022"
            ))
        
        # OpenAI models
        if os.getenv("OPENAI_API_KEY"):
            models.append(ModelConfig(
                provider=ModelProvider.OPENAI,
                model_name="gpt-4o"
            ))
        
        return models
    
    def get_best_available_model(self, prefer_local: bool = True) -> Optional[str]:
        """Get the best available model for browser automation.
        
        Args:
            prefer_local: Whether to prefer local models
            
        Returns:
            Best available model name or None
        """
        if prefer_local and self.ollama_manager.is_available():
            # Try to get best local model
            from .ollama_provider import get_best_available_model
            best_local = get_best_available_model()
            if best_local:
                return best_local
        
        # Fall back to cloud models
        import os
        
        if os.getenv("ANTHROPIC_API_KEY"):
            return "claude-3-5-sonnet-20241022"
        elif os.getenv("OPENAI_API_KEY"):
            return "gpt-4o"
        
        # Try local as last resort
        if self.ollama_manager.is_available():
            from .ollama_provider import get_best_available_model
            return get_best_available_model()
        
        return None
    
    def setup_recommended_environment(self, max_size_gb: float = 10.0) -> Dict[str, Any]:
        """Setup a recommended environment with local models.
        
        Args:
            max_size_gb: Maximum total model size to download
            
        Returns:
            Setup results
        """
        setup_results = {
            "success": False,
            "actions_taken": [],
            "models_available": [],
            "total_size_gb": 0.0,
            "recommendations": []
        }
        
        try:
            # Check Ollama availability
            if not self.ollama_manager.is_available():
                setup_results["recommendations"].append(
                    "Install and start Ollama: https://ollama.ai"
                )
                return setup_results
            
            # Auto-pull recommended models
            self.logger.info("Setting up recommended local models...")
            pulled_models = self.ollama_manager.auto_pull_recommended(max_size_gb)
            
            if pulled_models:
                setup_results["actions_taken"].append(
                    f"Pulled {len(pulled_models)} models: {', '.join(pulled_models)}"
                )
                setup_results["models_available"] = pulled_models
                
                # Calculate total size
                models = self.ollama_manager.list_models()
                total_size = sum(model.size_gb for model in models if model.name in pulled_models)
                setup_results["total_size_gb"] = total_size
                
                setup_results["success"] = True
                setup_results["recommendations"].append(
                    f"Environment ready! {len(pulled_models)} models available."
                )
            else:
                setup_results["recommendations"].append(
                    "No models were pulled. Check Ollama status and try manually: ollama pull llama3.1:8b"
                )
            
        except Exception as e:
            setup_results["recommendations"].append(f"Setup failed: {e}")
        
        return setup_results
    
    def create_optimized_config(self, model_preference: str = "balanced") -> HybridBrowserConfig:
        """Create an optimized configuration based on available models.
        
        Args:
            model_preference: "speed", "balanced", "quality", or "local"
            
        Returns:
            Optimized configuration
        """
        from .hybrid_config import HybridBrowserConfig
        
        config = HybridBrowserConfig()
        
        # Select best model based on preference
        if model_preference == "local":
            best_model = self.get_best_available_model(prefer_local=True)
        elif model_preference == "speed":
            # Prefer fast models
            if self.ollama_manager.is_available():
                fast_models = ["mistral:7b", "llama3.1:8b"]
                available_models = [m.name for m in self.ollama_manager.list_models()]
                for model in fast_models:
                    if model in available_models:
                        best_model = model
                        break
                else:
                    best_model = self.get_best_available_model()
            else:
                best_model = "claude-3-5-sonnet-20241022"  # Fast cloud model
        elif model_preference == "quality":
            # Prefer high-quality models
            import os
            if os.getenv("ANTHROPIC_API_KEY"):
                best_model = "claude-3-5-sonnet-20241022"
            elif self.ollama_manager.is_available():
                quality_models = ["qwen2.5:14b", "llama3.1:70b"]
                available_models = [m.name for m in self.ollama_manager.list_models()]
                for model in quality_models:
                    if model in available_models:
                        best_model = model
                        break
                else:
                    best_model = self.get_best_available_model()
            else:
                best_model = "gpt-4o"
        else:  # balanced
            best_model = self.get_best_available_model()
        
        if best_model:
            config.model.model_name = best_model
            
            # Set provider based on model
            if any(indicator in best_model.lower() for indicator in 
                  ["llama", "mistral", "codellama", "qwen", "llava"]):
                config.model.provider = ModelProvider.OLLAMA
                config.model.local_optimization = True
                
                # Optimize for local models
                config.performance.parallel_analysis = False  # Local models prefer sequential
                config.react.max_iterations = 30  # Fewer iterations for speed
                config.react.thinking_time_limit = 30  # Shorter thinking time
            else:
                # Cloud model optimizations
                config.performance.parallel_analysis = True
                config.react.max_iterations = 50
        
        return config
    
    def export_model_report(self, output_path: Path) -> bool:
        """Export a comprehensive model report.
        
        Args:
            output_path: Path to save the report
            
        Returns:
            True if successful
        """
        try:
            report = {
                "timestamp": time.time(),
                "system_status": self.get_system_status(),
                "model_recommendations": {
                    "speed": self.get_best_available_model(prefer_local=True),
                    "quality": self.get_best_available_model(prefer_local=False),
                    "local_only": self.get_best_available_model(prefer_local=True)
                },
                "setup_guide": {
                    "ollama_installation": "https://ollama.ai",
                    "recommended_models": self.ollama_manager.get_recommended_models(),
                    "quick_setup": [
                        "1. Install Ollama from https://ollama.ai",
                        "2. Start Ollama: ollama serve",
                        "3. Pull a model: ollama pull llama3.1:8b",
                        "4. Test: python -c 'from qutebrowser.api import ModelManager; ModelManager().test_all_available_models()'"
                    ]
                }
            }
            
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            self.logger.info(f"Model report exported to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export model report: {e}")
            return False


async def quick_model_test(model_name: Optional[str] = None) -> Dict[str, Any]:
    """Quick test of a specific model or best available.
    
    Args:
        model_name: Specific model to test, or None for best available
        
    Returns:
        Test results
    """
    manager = ModelManager()
    
    if model_name is None:
        model_name = manager.get_best_available_model()
        if not model_name:
            return {
                "success": False,
                "error": "No models available",
                "recommendations": ["Install Ollama and pull a model, or configure cloud API keys"]
            }
    
    # Test the specific model
    if any(indicator in model_name.lower() for indicator in 
          ["llama", "mistral", "codellama", "qwen", "llava"]):
        result = await manager._test_ollama_model(model_name)
    else:
        # Assume cloud model
        from .hybrid_config import ModelConfig, ModelProvider
        if "claude" in model_name.lower():
            config = ModelConfig(provider=ModelProvider.ANTHROPIC, model_name=model_name)
        else:
            config = ModelConfig(provider=ModelProvider.OPENAI, model_name=model_name)
        
        result = await manager._test_cloud_model(config)
    
    return {
        "model_name": result.model_name,
        "provider": result.provider,
        "success": result.success,
        "response_time": result.response_time,
        "error": result.error_message,
        "capabilities": result.capabilities
    }


def print_model_status():
    """Print a comprehensive model status report."""
    manager = ModelManager()
    status = manager.get_system_status()
    
    print("🤖 Hybrid Browser Model Status")
    print("=" * 40)
    
    # Ollama status
    ollama = status["providers"]["ollama"]
    print(f"\n🔧 Ollama Status: {ollama.get('setup_status', 'unknown')}")
    if ollama.get("available_models"):
        print(f"   📦 Models: {', '.join(ollama['available_models'])}")
    print(f"   💡 {ollama.get('message', 'Unknown status')}")
    
    # Cloud providers
    anthropic = status["providers"]["anthropic"]
    openai = status["providers"]["openai"]
    
    print(f"\n☁️ Cloud Providers:")
    print(f"   🟢 Anthropic: {'✅' if anthropic.get('available') else '❌'}")
    print(f"   🟢 OpenAI: {'✅' if openai.get('available') else '❌'}")
    
    # Recommendations
    print(f"\n📋 Recommendations:")
    for rec in status.get("recommendations", []):
        print(f"   {rec}")
    
    # Best available model
    best_model = manager.get_best_available_model()
    if best_model:
        print(f"\n🎯 Best Available Model: {best_model}")
    else:
        print(f"\n❌ No models available")
    
    print("\n" + "=" * 40)


if __name__ == "__main__":
    # Command line interface for model management
    import argparse
    
    parser = argparse.ArgumentParser(description="Model Management for Hybrid Browser")
    parser.add_argument("--status", action="store_true", help="Show model status")
    parser.add_argument("--test", type=str, help="Test specific model")
    parser.add_argument("--setup", action="store_true", help="Setup recommended environment")
    parser.add_argument("--report", type=str, help="Export model report to file")
    
    args = parser.parse_args()
    
    if args.status:
        print_model_status()
    elif args.test:
        result = asyncio.run(quick_model_test(args.test))
        print(f"Test result: {json.dumps(result, indent=2)}")
    elif args.setup:
        manager = ModelManager()
        result = manager.setup_recommended_environment()
        print(f"Setup result: {json.dumps(result, indent=2)}")
    elif args.report:
        manager = ModelManager()
        success = manager.export_model_report(Path(args.report))
        print(f"Report export: {'✅ Success' if success else '❌ Failed'}")
    else:
        print_model_status()
