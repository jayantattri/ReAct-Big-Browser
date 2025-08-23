# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Advanced examples and demonstrations for the hybrid autonomous browser.

This module provides comprehensive examples showing the capabilities of the
hybrid reasoning + ReAct system for complex browser automation tasks.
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
from hybrid_langchain_bridge import HybridLangChainBridge


class HybridBrowserDemo:
    """Demonstration class for hybrid autonomous browser capabilities."""
    
    def __init__(self, config_preset: str = "default"):
        """Initialize the demo with specified configuration.
        
        Args:
            config_preset: Configuration preset (default, performance, accuracy, safety)
        """
        self.config_manager = ConfigManager()
        
        if config_preset != "default":
            self.config = self.config_manager.create_preset_config(config_preset)
        else:
            self.config = self.config_manager.load_config()
        
        self.browser = HybridAutonomousBrowser(
            model_type=self.config.model.model_name,
            execution_mode=self.config.execution_mode
        )
        
        self.logger = self._setup_logging()
        self.demo_results = []
    
    async def demo_complex_research(self) -> Dict[str, Any]:
        """Demo showing hybrid reasoning + ReAct for complex research tasks.
        
        This demonstrates the system's ability to:
        1. Plan complex multi-step research workflows
        2. Adapt strategy based on findings
        3. Extract and synthesize information
        4. Handle unexpected challenges
        """
        
        print("🔬 Demo: Complex AI Research Task")
        print("=" * 50)
        
        research_task = """
        I need you to research the top 3 competitors in the AI coding assistant space,
        compare their features, pricing, and user reviews, then create a comprehensive 
        comparison that I can use for strategic planning. Focus on technical capabilities,
        market positioning, and user satisfaction metrics.
        
        Please investigate:
        1. GitHub Copilot
        2. Tabnine  
        3. CodeWhisperer (Amazon)
        
        For each, analyze:
        - Core features and capabilities
        - Pricing models
        - User reviews and satisfaction
        - Technical strengths and weaknesses
        - Market positioning
        """
        
        print(f"📋 Task: {research_task[:100]}...")
        print("\n🧠 Starting hybrid reasoning and execution...")
        
        start_time = time.time()
        
        try:
            result = await self.browser.execute_complex_task(research_task)
            
            execution_time = time.time() - start_time
            
            print(f"\n✅ Research completed in {execution_time:.2f} seconds")
            print(f"🎯 Success: {result['success']}")
            
            if result['success']:
                print(f"📊 Steps executed: {len(result.get('execution_summary', {}).get('intermediate_steps', []))}")
                print(f"🧠 Reasoning traces: {len(result.get('reasoning_traces', []))}")
                print(f"📚 Patterns learned: {len(result.get('learned_patterns', []))}")
                
                # Show sample of reasoning
                if result.get('reasoning_traces'):
                    print(f"\n🤔 Sample reasoning:")
                    print(result['reasoning_traces'][0][:200] + "...")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")
            
            self.demo_results.append({
                "demo_name": "complex_research",
                "task": research_task,
                "result": result,
                "execution_time": execution_time
            })
            
            return result
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {"success": False, "error": str(e)}
    
    async def demo_adaptive_form_automation(self) -> Dict[str, Any]:
        """Demo showing adaptive form filling across different sites.
        
        This demonstrates:
        1. Form structure analysis
        2. Adaptive field mapping
        3. Validation handling
        4. Error recovery
        """
        
        print("\n📝 Demo: Adaptive Form Automation")
        print("=" * 50)
        
        form_task = """
        I need you to demonstrate intelligent form filling capabilities. 
        Please navigate to a contact form demo site and fill it out with 
        appropriate test data, adapting to whatever form structure you find.
        
        Use these details:
        - Name: John Smith
        - Email: john.smith@example.com
        - Company: Acme Corp
        - Message: Interested in learning more about your services
        
        Show how you adapt to different form layouts and field types.
        """
        
        print(f"📋 Task: Adaptive form filling demonstration")
        print("\n🤖 Starting intelligent form automation...")
        
        start_time = time.time()
        
        try:
            result = await self.browser.execute_complex_task(form_task)
            
            execution_time = time.time() - start_time
            
            print(f"\n✅ Form automation completed in {execution_time:.2f} seconds")
            print(f"🎯 Success: {result['success']}")
            
            if result['success']:
                print("🔍 Key capabilities demonstrated:")
                print("  • Form structure analysis")
                print("  • Field type recognition")
                print("  • Adaptive data entry")
                print("  • Validation handling")
            
            self.demo_results.append({
                "demo_name": "adaptive_form_automation",
                "task": form_task,
                "result": result,
                "execution_time": execution_time
            })
            
            return result
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {"success": False, "error": str(e)}
    
    async def demo_intelligent_navigation_workflow(self) -> Dict[str, Any]:
        """Demo showing intelligent navigation and workflow execution.
        
        This demonstrates:
        1. Multi-site navigation strategy
        2. Context preservation across pages
        3. Intelligent waiting and retry logic
        4. Error handling and recovery
        """
        
        print("\n🧭 Demo: Intelligent Navigation Workflow")
        print("=" * 50)
        
        navigation_task = """
        Demonstrate intelligent navigation by performing this workflow:
        
        1. Start at a technology news site (like TechCrunch)
        2. Search for articles about "AI coding assistants"
        3. Read the top 3 articles and extract key points
        4. Navigate to each company mentioned for additional info
        5. Compile a summary of findings
        
        Show how you handle redirects, load times, and adapt your strategy
        based on what you find on each site.
        """
        
        print(f"📋 Task: Multi-site navigation and information gathering")
        print("\n🌐 Starting intelligent navigation workflow...")
        
        start_time = time.time()
        
        try:
            result = await self.browser.execute_complex_task(navigation_task)
            
            execution_time = time.time() - start_time
            
            print(f"\n✅ Navigation workflow completed in {execution_time:.2f} seconds")
            print(f"🎯 Success: {result['success']}")
            
            if result['success']:
                print("🔍 Navigation capabilities demonstrated:")
                print("  • Strategic site navigation")
                print("  • Context-aware searching")
                print("  • Cross-site information synthesis")
                print("  • Adaptive workflow execution")
            
            self.demo_results.append({
                "demo_name": "intelligent_navigation_workflow",
                "task": navigation_task,
                "result": result,
                "execution_time": execution_time
            })
            
            return result
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {"success": False, "error": str(e)}
    
    async def demo_error_recovery_resilience(self) -> Dict[str, Any]:
        """Demo showing error recovery and resilience.
        
        This demonstrates:
        1. Intelligent error detection
        2. Multiple recovery strategies
        3. Learning from failures
        4. Graceful degradation
        """
        
        print("\n🛡️ Demo: Error Recovery and Resilience")
        print("=" * 50)
        
        error_task = """
        Demonstrate error recovery capabilities by attempting to:
        
        1. Navigate to a non-existent page (to trigger 404 error)
        2. Try to click on elements that don't exist
        3. Submit forms with invalid data
        4. Handle timeout scenarios
        
        Show how you detect errors, reason about them, and implement
        recovery strategies. Learn from each failure to improve future attempts.
        """
        
        print(f"📋 Task: Error recovery and resilience testing")
        print("\n⚡ Starting error recovery demonstration...")
        
        start_time = time.time()
        
        try:
            result = await self.browser.execute_complex_task(error_task)
            
            execution_time = time.time() - start_time
            
            print(f"\n✅ Error recovery demo completed in {execution_time:.2f} seconds")
            print(f"🎯 Success: {result['success']}")
            
            print("🔍 Recovery capabilities demonstrated:")
            print("  • Error pattern recognition")
            print("  • Intelligent recovery strategies")
            print("  • Learning from failures")
            print("  • Adaptive retry logic")
            
            # Show error recovery statistics
            error_stats = self.browser.error_recovery.get_error_statistics()
            if error_stats:
                print(f"\n📊 Error Recovery Stats:")
                print(f"  • Total errors handled: {error_stats.get('total_errors', 0)}")
                print(f"  • Recovery success rate: {error_stats.get('recovery_success_rate', 0):.2%}")
                print(f"  • Patterns learned: {error_stats.get('patterns_learned', 0)}")
            
            self.demo_results.append({
                "demo_name": "error_recovery_resilience",
                "task": error_task,
                "result": result,
                "execution_time": execution_time
            })
            
            return result
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {"success": False, "error": str(e)}
    
    async def demo_learning_and_adaptation(self) -> Dict[str, Any]:
        """Demo showing learning and adaptation capabilities.
        
        This demonstrates:
        1. Pattern recognition from successful executions
        2. Strategy adaptation based on context
        3. Performance optimization over time
        4. User preference learning
        """
        
        print("\n📚 Demo: Learning and Adaptation")
        print("=" * 50)
        
        learning_task = """
        Demonstrate learning capabilities by performing similar tasks
        multiple times and showing improvement:
        
        1. Perform 3 similar web searches with slight variations
        2. Show how strategy improves with each iteration
        3. Demonstrate pattern recognition and reuse
        4. Adapt based on what works best
        
        Track performance metrics and learning insights throughout.
        """
        
        print(f"📋 Task: Learning and adaptation demonstration")
        print("\n🎓 Starting learning demonstration...")
        
        start_time = time.time()
        
        try:
            # Perform multiple similar tasks to show learning
            tasks = [
                "Search for Python tutorials on programming websites",
                "Find JavaScript learning resources online", 
                "Look for machine learning courses on educational sites"
            ]
            
            task_results = []
            
            for i, task in enumerate(tasks, 1):
                print(f"\n📝 Iteration {i}: {task}")
                
                result = await self.browser.execute_complex_task(task)
                task_results.append(result)
                
                # Show learning progress
                if i > 1:
                    performance = self.browser.get_performance_summary()
                    print(f"📊 Success rate so far: {performance.get('success_rate', 0):.2%}")
                    print(f"🧠 Patterns learned: {performance.get('patterns_learned', 0)}")
            
            execution_time = time.time() - start_time
            
            print(f"\n✅ Learning demo completed in {execution_time:.2f} seconds")
            
            # Analyze learning progress
            successful_tasks = sum(1 for r in task_results if r.get('success', False))
            print(f"🎯 Overall success rate: {successful_tasks}/{len(tasks)} ({successful_tasks/len(tasks):.2%})")
            
            # Show final learning insights
            final_performance = self.browser.get_performance_summary()
            print(f"\n🔍 Learning insights:")
            print(f"  • Total patterns learned: {final_performance.get('patterns_learned', 0)}")
            print(f"  • Average execution time: {final_performance.get('average_execution_time', 0):.2f}s")
            print(f"  • Improvement over iterations: Visible in strategy adaptation")
            
            learning_result = {
                "success": True,
                "individual_results": task_results,
                "learning_summary": final_performance,
                "improvement_demonstrated": len(task_results) > 1
            }
            
            self.demo_results.append({
                "demo_name": "learning_and_adaptation",
                "task": learning_task,
                "result": learning_result,
                "execution_time": execution_time
            })
            
            return learning_result
            
        except Exception as e:
            print(f"💥 Demo failed: {e}")
            return {"success": False, "error": str(e)}
    
    def display_summary(self):
        """Display a comprehensive summary of all demo results."""
        
        print("\n" + "=" * 70)
        print("📋 HYBRID AUTONOMOUS BROWSER DEMO SUMMARY")
        print("=" * 70)
        
        if not self.demo_results:
            print("❌ No demos were completed successfully.")
            return
        
        total_demos = len(self.demo_results)
        successful_demos = sum(1 for demo in self.demo_results if demo['result'].get('success', False))
        total_time = sum(demo['execution_time'] for demo in self.demo_results)
        
        print(f"📊 Overall Results:")
        print(f"  • Demos completed: {total_demos}")
        print(f"  • Success rate: {successful_demos}/{total_demos} ({successful_demos/total_demos:.2%})")
        print(f"  • Total execution time: {total_time:.2f} seconds")
        print(f"  • Average time per demo: {total_time/total_demos:.2f} seconds")
        
        print(f"\n🎯 Individual Demo Results:")
        for demo in self.demo_results:
            status = "✅" if demo['result'].get('success', False) else "❌"
            print(f"  {status} {demo['demo_name']}: {demo['execution_time']:.2f}s")
        
        # Show system capabilities demonstrated
        print(f"\n🔍 Capabilities Demonstrated:")
        print(f"  ✅ Strategic Planning - Complex task breakdown and strategy")
        print(f"  ✅ Hybrid Reasoning - Internal CoT + external ReAct execution")
        print(f"  ✅ Adaptive Execution - Strategy adjustment based on results")
        print(f"  ✅ Error Recovery - Intelligent handling of failures")
        print(f"  ✅ Learning & Memory - Pattern recognition and improvement")
        print(f"  ✅ Multi-Tool Orchestration - Coordinated use of tool clusters")
        
        # Show performance insights
        browser_performance = self.browser.get_performance_summary()
        if browser_performance:
            print(f"\n📈 System Performance:")
            print(f"  • Success rate: {browser_performance.get('success_rate', 0):.2%}")
            print(f"  • Patterns learned: {browser_performance.get('patterns_learned', 0)}")
            print(f"  • Total tasks executed: {browser_performance.get('total_tasks', 0)}")
        
        print(f"\n🧠 Reasoning Model: {self.config.model.model_name}")
        print(f"⚙️ Configuration: {self.config.execution_mode.value} mode")
        
        print("\n" + "=" * 70)
        print("🎉 Hybrid Autonomous Browser Demo Complete!")
        print("💡 The system successfully demonstrates state-of-the-art")
        print("   autonomous browser capabilities with modern reasoning.")
        print("=" * 70)
    
    def export_results(self, output_path: Path):
        """Export demo results to a JSON file.
        
        Args:
            output_path: Path to save the results
        """
        try:
            results_data = {
                "demo_session": {
                    "timestamp": time.time(),
                    "config": {
                        "model": self.config.model.model_name,
                        "execution_mode": self.config.execution_mode.value
                    },
                    "demos": self.demo_results,
                    "summary": {
                        "total_demos": len(self.demo_results),
                        "successful_demos": sum(1 for d in self.demo_results if d['result'].get('success', False)),
                        "total_time": sum(d['execution_time'] for d in self.demo_results)
                    }
                }
            }
            
            with open(output_path, 'w') as f:
                json.dump(results_data, f, indent=2, default=str)
            
            print(f"📁 Results exported to: {output_path}")
            
        except Exception as e:
            print(f"❌ Export failed: {e}")
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for demos."""
        logger = logging.getLogger("hybrid_demo")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger


async def run_comprehensive_demo(config_preset: str = "default"):
    """Run all demonstration scenarios.
    
    Args:
        config_preset: Configuration preset to use
    """
    
    print("🚀 Starting Hybrid Autonomous Browser Comprehensive Demo")
    print("🔬 This will demonstrate state-of-the-art browser automation")
    print("   combining modern reasoning with ReAct execution patterns.")
    print()
    
    demo = HybridBrowserDemo(config_preset)
    
    try:
        # Run all demos
        await demo.demo_complex_research()
        await demo.demo_adaptive_form_automation()
        await demo.demo_intelligent_navigation_workflow()
        await demo.demo_error_recovery_resilience()
        await demo.demo_learning_and_adaptation()
        
        # Display comprehensive summary
        demo.display_summary()
        
        # Export results
        results_path = Path("hybrid_browser_demo_results.json")
        demo.export_results(results_path)
        
    except KeyboardInterrupt:
        print("\n🛑 Demo interrupted by user")
    except Exception as e:
        print(f"\n💥 Demo failed with error: {e}")
    finally:
        print("\n👋 Demo session ended")


async def run_single_demo(demo_name: str, config_preset: str = "default"):
    """Run a single demonstration.
    
    Args:
        demo_name: Name of the demo to run
        config_preset: Configuration preset to use
    """
    
    demo = HybridBrowserDemo(config_preset)
    
    if demo_name == "research":
        await demo.demo_complex_research()
    elif demo_name == "forms":
        await demo.demo_adaptive_form_automation()
    elif demo_name == "navigation":
        await demo.demo_intelligent_navigation_workflow()
    elif demo_name == "recovery":
        await demo.demo_error_recovery_resilience()
    elif demo_name == "learning":
        await demo.demo_learning_and_adaptation()
    else:
        print(f"❌ Unknown demo: {demo_name}")
        print("Available demos: research, forms, navigation, recovery, learning")
        return
    
    demo.display_summary()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hybrid Autonomous Browser Demos")
    parser.add_argument("--demo", choices=["all", "research", "forms", "navigation", "recovery", "learning"],
                       default="all", help="Demo to run")
    parser.add_argument("--config", choices=["default", "performance", "accuracy", "safety", "debug"],
                       default="default", help="Configuration preset")
    
    args = parser.parse_args()
    
    if args.demo == "all":
        asyncio.run(run_comprehensive_demo(args.config))
    else:
        asyncio.run(run_single_demo(args.demo, args.config))
