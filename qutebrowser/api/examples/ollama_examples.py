# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Examples and demonstrations for Ollama local model integration.

This module provides comprehensive examples showing how to use the hybrid
autonomous browser with local Ollama models.
"""

import asyncio
import time
import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from hybrid_autonomous_browser import HybridAutonomousBrowser, ExecutionMode
from hybrid_config import ConfigManager, HybridBrowserConfig
from ollama_provider import OllamaManager, setup_ollama_environment
from model_management import ModelManager, print_model_status, quick_model_test


class OllamaDemo:
    """Demonstration class for Ollama integration."""
    
    def __init__(self):
        """Initialize Ollama demo."""
        self.manager = OllamaManager()
        self.model_manager = ModelManager()
        self.logger = self._setup_logging()
        
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for demos."""
        logger = logging.getLogger("ollama_demo")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def check_environment(self) -> Dict[str, Any]:
        """Check Ollama environment and provide setup guidance.
        
        Returns:
            Environment status and recommendations
        """
        print("🔍 Checking Ollama Environment...")
        print("=" * 50)
        
        status = setup_ollama_environment()
        
        print(f"🤖 Ollama Status: {status['setup_status']}")
        print(f"💡 {status['message']}")
        
        if status.get('available_models'):
            print(f"\n📦 Available Models:")
            for model in status['available_models']:
                print(f"   • {model}")
        
        print(f"\n🎯 Recommended Models:")
        for model in status['recommended_models']:
            print(f"   • {model}")
        
        if status['setup_status'] != 'ready':
            print(f"\n📋 Setup Instructions:")
            print(f"   1. Install Ollama: https://ollama.ai")
            print(f"   2. Start Ollama: ollama serve")
            print(f"   3. Pull a model: ollama pull llama3.1:8b")
            print(f"   4. Test: python -m qutebrowser.api.examples.ollama_examples test")
        
        print("=" * 50)
        return status
    
    async def quick_setup(self, max_size_gb: float = 8.0) -> Dict[str, Any]:
        """Quick setup with automatic model pulling.
        
        Args:
            max_size_gb: Maximum model size to download
            
        Returns:
            Setup results
        """
        print("🚀 Quick Ollama Setup")
        print("=" * 30)
        
        if not self.manager.is_available():
            return {
                "success": False,
                "message": "Ollama not available. Please install and start Ollama first."
            }
        
        print(f"📥 Auto-pulling recommended models (max {max_size_gb}GB)...")
        
        pulled_models = self.manager.auto_pull_recommended(max_size_gb)
        
        if pulled_models:
            print(f"✅ Successfully set up {len(pulled_models)} models:")
            for model in pulled_models:
                print(f"   • {model}")
            
            return {
                "success": True,
                "models": pulled_models,
                "message": f"Ready to use with {len(pulled_models)} local models!"
            }
        else:
            return {
                "success": False,
                "message": "No models were pulled. Check your connection and try manual setup."
            }
    
    async def test_local_models(self) -> Dict[str, Any]:
        """Test all available local models.
        
        Returns:
            Test results for all models
        """
        print("🧪 Testing Local Models")
        print("=" * 30)
        
        if not self.manager.is_available():
            print("❌ Ollama not available")
            return {"success": False, "error": "Ollama not available"}
        
        models = self.manager.list_models()
        
        if not models:
            print("❌ No models found")
            return {"success": False, "error": "No models available"}
        
        test_results = []
        
        for model in models:
            print(f"\n🔬 Testing {model.name}...")
            
            try:
                result = await quick_model_test(model.name)
                
                if result["success"]:
                    print(f"   ✅ Success ({result['response_time']:.2f}s)")
                else:
                    print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
                
                test_results.append(result)
                
            except Exception as e:
                print(f"   💥 Error: {e}")
                test_results.append({
                    "model_name": model.name,
                    "success": False,
                    "error": str(e)
                })
        
        successful_tests = [r for r in test_results if r["success"]]
        
        print(f"\n📊 Results: {len(successful_tests)}/{len(test_results)} models working")
        
        return {
            "success": len(successful_tests) > 0,
            "total_models": len(test_results),
            "working_models": len(successful_tests),
            "results": test_results
        }
    
    async def demo_with_local_model(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Demonstrate browser automation with a local model.
        
        Args:
            model_name: Specific model to use, or None for best available
            
        Returns:
            Demo results
        """
        print("🎯 Local Model Browser Demo")
        print("=" * 35)
        
        # Get best available model if not specified
        if model_name is None:
            model_name = self.model_manager.get_best_available_model(prefer_local=True)
            if not model_name:
                return {
                    "success": False,
                    "error": "No local models available"
                }
        
        print(f"🤖 Using model: {model_name}")
        
        # Create browser with local optimizations
        try:
            browser = HybridAutonomousBrowser(
                model_type=model_name,
                execution_mode=ExecutionMode.AUTONOMOUS
            )
            
            print(f"✅ Browser initialized with local optimizations")
            
            # Run a simple demonstration task
            demo_task = """
            Demonstrate local model capabilities by analyzing this request:
            
            "Show me how to search for Python tutorials and explain what you find."
            
            This is a test to verify local model integration is working properly.
            Focus on showing your reasoning process and available capabilities.
            """
            
            print(f"\n🧠 Executing demo task...")
            
            start_time = time.time()
            result = await browser.execute_complex_task(demo_task)
            execution_time = time.time() - start_time
            
            print(f"\n📊 Demo Results:")
            print(f"   ⏱️ Execution time: {execution_time:.2f}s")
            print(f"   🎯 Success: {result['success']}")
            
            if result['success']:
                print(f"   📝 Steps executed: {len(result.get('execution_summary', {}).get('intermediate_steps', []))}")
                print(f"   🧠 Reasoning traces: {len(result.get('reasoning_traces', []))}")
                
                # Show performance insights
                performance = browser.get_performance_summary()
                if performance:
                    print(f"   📈 Success rate: {performance.get('success_rate', 0):.2%}")
            else:
                print(f"   ❌ Error: {result.get('error', 'Unknown error')}")
            
            return {
                "success": result['success'],
                "model_name": model_name,
                "execution_time": execution_time,
                "result": result
            }
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {
                "success": False,
                "model_name": model_name,
                "error": str(e)
            }
    
    async def performance_comparison(self) -> Dict[str, Any]:
        """Compare performance across different local models.
        
        Returns:
            Performance comparison results
        """
        print("📊 Local Model Performance Comparison")
        print("=" * 45)
        
        models = self.manager.list_models()
        
        if len(models) < 2:
            print("❌ Need at least 2 models for comparison")
            return {"success": False, "error": "Insufficient models for comparison"}
        
        comparison_results = []
        
        # Simple test task for comparison
        test_task = "Analyze this request: 'Navigate to a search engine and look for AI news.' Explain your approach."
        
        for model in models[:5]:  # Test up to 5 models
            print(f"\n🔬 Testing {model.name}...")
            
            try:
                browser = HybridAutonomousBrowser(
                    model_type=model.name,
                    execution_mode=ExecutionMode.AUTONOMOUS
                )
                
                start_time = time.time()
                result = await browser.execute_complex_task(test_task)
                execution_time = time.time() - start_time
                
                comparison_results.append({
                    "model_name": model.name,
                    "model_size_gb": model.size_gb,
                    "success": result['success'],
                    "execution_time": execution_time,
                    "response_quality": self._assess_response_quality(result),
                    "error": result.get('error') if not result['success'] else None
                })
                
                status = "✅" if result['success'] else "❌"
                print(f"   {status} {execution_time:.2f}s")
                
            except Exception as e:
                print(f"   💥 Error: {e}")
                comparison_results.append({
                    "model_name": model.name,
                    "model_size_gb": model.size_gb,
                    "success": False,
                    "execution_time": 0.0,
                    "error": str(e)
                })
        
        # Analysis
        successful_results = [r for r in comparison_results if r["success"]]
        
        if successful_results:
            fastest = min(successful_results, key=lambda x: x["execution_time"])
            print(f"\n🏆 Fastest model: {fastest['model_name']} ({fastest['execution_time']:.2f}s)")
        
        print(f"\n📋 Summary:")
        print(f"   • Models tested: {len(comparison_results)}")
        print(f"   • Successful: {len(successful_results)}")
        print(f"   • Average time: {sum(r['execution_time'] for r in successful_results) / len(successful_results):.2f}s" if successful_results else "N/A")
        
        return {
            "success": len(successful_results) > 0,
            "results": comparison_results,
            "summary": {
                "total_tested": len(comparison_results),
                "successful": len(successful_results),
                "fastest_model": fastest['model_name'] if successful_results else None
            }
        }
    
    def _assess_response_quality(self, result: Dict[str, Any]) -> float:
        """Assess the quality of a model's response.
        
        Args:
            result: Task execution result
            
        Returns:
            Quality score between 0.0 and 1.0
        """
        if not result.get('success'):
            return 0.0
        
        # Simple quality assessment based on available data
        quality_score = 0.5  # Base score
        
        # Check for reasoning traces
        if result.get('reasoning_traces'):
            quality_score += 0.2
        
        # Check for execution steps
        steps = result.get('execution_summary', {}).get('intermediate_steps', [])
        if len(steps) > 0:
            quality_score += 0.2
        
        # Check for learned patterns
        if result.get('learned_patterns'):
            quality_score += 0.1
        
        return min(quality_score, 1.0)
    
    def show_model_capabilities(self):
        """Show capabilities of all available models."""
        print("🎯 Model Capabilities Overview")
        print("=" * 40)
        
        models = self.manager.list_models()
        
        if not models:
            print("❌ No models available")
            return
        
        for model in models:
            print(f"\n📦 {model.name}")
            print(f"   💾 Size: {model.size_gb:.1f} GB")
            print(f"   📅 Modified: {model.modified_at}")
            
            # Get model info if available
            info = self.manager.show_model_info(model.name)
            if info:
                details = info.get('details', {})
                if details:
                    print(f"   🔧 Family: {details.get('family', 'Unknown')}")
                    print(f"   📊 Parameters: {details.get('parameter_size', 'Unknown')}")
                    print(f"   🧠 Context: {details.get('context_length', 'Unknown')}")
            
            # Assess capabilities based on model name
            capabilities = []
            model_lower = model.name.lower()
            
            if "llava" in model_lower:
                capabilities.append("Vision")
            if "code" in model_lower or "codellama" in model_lower:
                capabilities.append("Code Generation")
            if "chat" in model_lower or "instruct" in model_lower:
                capabilities.append("Instruction Following")
            if any(size in model_lower for size in ["70b", "34b", "13b"]):
                capabilities.append("Advanced Reasoning")
            
            capabilities.append("Browser Automation")
            
            if capabilities:
                print(f"   ⭐ Capabilities: {', '.join(capabilities)}")
    
    def create_setup_guide(self, output_path: Path):
        """Create a comprehensive setup guide.
        
        Args:
            output_path: Path to save the guide
        """
        guide = {
            "title": "Ollama Setup Guide for Hybrid Autonomous Browser",
            "steps": [
                {
                    "step": 1,
                    "title": "Install Ollama",
                    "description": "Download and install Ollama from https://ollama.ai",
                    "commands": [
                        "# On macOS/Linux:",
                        "curl -fsSL https://ollama.ai/install.sh | sh",
                        "",
                        "# On Windows:",
                        "# Download from https://ollama.ai/download"
                    ]
                },
                {
                    "step": 2,
                    "title": "Start Ollama Server",
                    "description": "Start the Ollama server",
                    "commands": [
                        "ollama serve"
                    ]
                },
                {
                    "step": 3,
                    "title": "Pull Recommended Models",
                    "description": "Download models optimized for browser automation",
                    "commands": [
                        "# Fast and efficient (4.7GB)",
                        "ollama pull llama3.1:8b",
                        "",
                        "# Good for technical tasks (7.3GB)",
                        "ollama pull codellama:13b",
                        "",
                        "# Best reasoning capabilities (8.7GB)",
                        "ollama pull qwen2.5:14b",
                        "",
                        "# Vision capabilities (7.7GB)",
                        "ollama pull llava:13b"
                    ]
                },
                {
                    "step": 4,
                    "title": "Test Integration",
                    "description": "Verify everything is working",
                    "commands": [
                        "python -m qutebrowser.api.examples.ollama_examples test",
                        "python -m qutebrowser.api.examples.ollama_examples demo"
                    ]
                }
            ],
            "tips": [
                "Start with llama3.1:8b for the best balance of speed and capability",
                "Use qwen2.5:14b for tasks requiring advanced reasoning",
                "Use codellama:13b for technical/programming-related browser tasks",
                "Monitor system resources - larger models need more RAM",
                "Local models provide privacy and cost benefits but are slower than cloud models"
            ],
            "troubleshooting": [
                {
                    "issue": "Ollama not found",
                    "solution": "Ensure Ollama is installed and in your PATH"
                },
                {
                    "issue": "Model pulls slowly",
                    "solution": "Check internet connection and available disk space"
                },
                {
                    "issue": "High memory usage",
                    "solution": "Use smaller models like llama3.1:8b or mistral:7b"
                },
                {
                    "issue": "Slow responses",
                    "solution": "This is normal for local models - configure longer timeouts"
                }
            ]
        }
        
        try:
            with open(output_path, 'w') as f:
                json.dump(guide, f, indent=2)
            
            print(f"📖 Setup guide created: {output_path}")
            
        except Exception as e:
            print(f"❌ Failed to create guide: {e}")


async def run_environment_check():
    """Run environment check and setup guidance."""
    demo = OllamaDemo()
    status = demo.check_environment()
    
    if status['setup_status'] == 'ready':
        print("\n🎉 Environment is ready! Try running a demo:")
        print("   python -m qutebrowser.api.examples.ollama_examples demo")
    else:
        print("\n⚠️ Setup needed. Follow the recommendations above.")


async def run_quick_setup():
    """Run quick setup with auto-model pulling."""
    demo = OllamaDemo()
    result = await demo.quick_setup()
    
    if result['success']:
        print(f"\n🎉 Setup complete! Ready to use with {len(result['models'])} models.")
        print("   Try: python -m qutebrowser.api.examples.ollama_examples demo")
    else:
        print(f"\n❌ Setup failed: {result['message']}")


async def run_model_test():
    """Test all available local models."""
    demo = OllamaDemo()
    results = await demo.test_local_models()
    
    if results['success']:
        print(f"\n✅ Testing complete: {results['working_models']} models working")
    else:
        print(f"\n❌ Testing failed: {results.get('error', 'Unknown error')}")


async def run_demo(model_name: Optional[str] = None):
    """Run browser automation demo with local model."""
    demo = OllamaDemo()
    result = await demo.demo_with_local_model(model_name)
    
    if result['success']:
        print(f"\n🎉 Demo successful with {result['model_name']}!")
        print(f"   Execution time: {result['execution_time']:.2f}s")
    else:
        print(f"\n❌ Demo failed: {result.get('error', 'Unknown error')}")


async def run_performance_comparison():
    """Run performance comparison across models."""
    demo = OllamaDemo()
    results = await demo.performance_comparison()
    
    if results['success']:
        print(f"\n📊 Comparison complete!")
        fastest = results['summary'].get('fastest_model')
        if fastest:
            print(f"   🏆 Fastest model: {fastest}")
    else:
        print(f"\n❌ Comparison failed: {results.get('error', 'Unknown error')}")


def show_capabilities():
    """Show model capabilities overview."""
    demo = OllamaDemo()
    demo.show_model_capabilities()


def create_setup_guide():
    """Create setup guide."""
    demo = OllamaDemo()
    guide_path = Path("ollama_setup_guide.json")
    demo.create_setup_guide(guide_path)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ollama Integration Examples")
    parser.add_argument("command", choices=[
        "check", "setup", "test", "demo", "compare", "capabilities", "guide"
    ], help="Command to run")
    parser.add_argument("--model", type=str, help="Specific model name for demo")
    
    args = parser.parse_args()
    
    if args.command == "check":
        asyncio.run(run_environment_check())
    elif args.command == "setup":
        asyncio.run(run_quick_setup())
    elif args.command == "test":
        asyncio.run(run_model_test())
    elif args.command == "demo":
        asyncio.run(run_demo(args.model))
    elif args.command == "compare":
        asyncio.run(run_performance_comparison())
    elif args.command == "capabilities":
        show_capabilities()
    elif args.command == "guide":
        create_setup_guide()
    else:
        print("Unknown command. Use --help for available commands.")
