# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Testing framework for hybrid autonomous browser system.

This module provides comprehensive testing capabilities for validating
the hybrid reasoning + ReAct browser automation system.
"""

import asyncio
import time
import json
import unittest
from typing import Dict, Any, List, Optional, Callable
from pathlib import Path
from dataclasses import dataclass
from unittest.mock import Mock, patch

import sys
sys.path.append(str(Path(__file__).parent.parent))

from hybrid_autonomous_browser import HybridAutonomousBrowser, ExecutionMode
from hybrid_config import ConfigManager, HybridBrowserConfig
from hybrid_langchain_bridge import HybridLangChainBridge
from hybrid_big_tools import HybridToolRegistry
from hybrid_error_recovery import HybridErrorRecovery
from hybrid_memory_system import HybridReActMemory


@dataclass
class TestCase:
    """A test case for the hybrid browser system."""
    name: str
    description: str
    task: str
    expected_success: bool
    expected_capabilities: List[str]
    timeout: int = 60
    setup_function: Optional[Callable] = None
    validation_function: Optional[Callable] = None


@dataclass
class TestResult:
    """Result of a test case execution."""
    test_name: str
    success: bool
    execution_time: float
    actual_result: Dict[str, Any]
    error_message: Optional[str] = None
    validation_passed: bool = True
    performance_metrics: Optional[Dict[str, Any]] = None


class HybridBrowserTestFramework:
    """Comprehensive testing framework for hybrid autonomous browser."""
    
    def __init__(self, config_preset: str = "default"):
        """Initialize the testing framework.
        
        Args:
            config_preset: Configuration preset for testing
        """
        self.config_manager = ConfigManager()
        self.config = self.config_manager.create_preset_config(config_preset)
        
        # Use mock browser for testing when needed
        self.use_mock = False
        self.browser: Optional[HybridAutonomousBrowser] = None
        
        self.test_results: List[TestResult] = []
        self.test_cases = self._define_test_cases()
    
    def _define_test_cases(self) -> List[TestCase]:
        """Define comprehensive test cases."""
        return [
            TestCase(
                name="basic_planning",
                description="Test basic planning tool functionality",
                task="analyze_task 'navigate to example.com'",
                expected_success=True,
                expected_capabilities=["planning", "task_analysis"]
            ),
            
            TestCase(
                name="navigation_tool",
                description="Test navigation tool capabilities",
                task="navigate https://example.com",
                expected_success=True,
                expected_capabilities=["navigation", "url_handling"]
            ),
            
            TestCase(
                name="interaction_tool",
                description="Test interaction tool functionality",
                task="smart_click button",
                expected_success=True,
                expected_capabilities=["interaction", "element_detection"]
            ),
            
            TestCase(
                name="analysis_tool",
                description="Test page analysis capabilities",
                task="deep_content_analysis",
                expected_success=True,
                expected_capabilities=["analysis", "content_understanding"]
            ),
            
            TestCase(
                name="automation_workflow",
                description="Test automation tool workflows",
                task="intelligent_form_fill {'name': 'test', 'email': 'test@example.com'}",
                expected_success=True,
                expected_capabilities=["automation", "form_handling"]
            ),
            
            TestCase(
                name="error_recovery",
                description="Test error recovery mechanisms",
                task="navigate invalid://url",
                expected_success=False,  # Should fail but recover gracefully
                expected_capabilities=["error_handling", "recovery"]
            ),
            
            TestCase(
                name="complex_reasoning",
                description="Test complex reasoning capabilities",
                task="Research and compare two websites for usability",
                expected_success=True,
                expected_capabilities=["reasoning", "comparison", "analysis"],
                timeout=120
            ),
            
            TestCase(
                name="memory_learning",
                description="Test memory and learning systems",
                task="Remember this preference: I prefer dark mode websites",
                expected_success=True,
                expected_capabilities=["memory", "learning", "preferences"]
            ),
            
            TestCase(
                name="adaptive_strategy",
                description="Test adaptive strategy execution",
                task="Find contact information on a website, adapting to any layout",
                expected_success=True,
                expected_capabilities=["adaptation", "strategy", "flexibility"]
            ),
            
            TestCase(
                name="performance_optimization",
                description="Test performance optimization features",
                task="Execute multiple quick navigation tasks efficiently",
                expected_success=True,
                expected_capabilities=["performance", "optimization", "efficiency"]
            )
        ]
    
    async def run_all_tests(self) -> Dict[str, Any]:
        """Run all test cases and return comprehensive results.
        
        Returns:
            Dictionary containing test results and summary
        """
        print("🧪 Starting Hybrid Browser Test Suite")
        print("=" * 50)
        
        start_time = time.time()
        
        # Initialize browser for testing
        if not self.use_mock:
            self.browser = HybridAutonomousBrowser(
                model_type=self.config.model.model_name,
                execution_mode=ExecutionMode.DEBUG
            )
        
        passed_tests = 0
        total_tests = len(self.test_cases)
        
        for i, test_case in enumerate(self.test_cases, 1):
            print(f"\n📝 Test {i}/{total_tests}: {test_case.name}")
            print(f"   {test_case.description}")
            
            try:
                result = await self._run_single_test(test_case)
                self.test_results.append(result)
                
                if result.success and result.validation_passed:
                    passed_tests += 1
                    print(f"   ✅ PASSED ({result.execution_time:.2f}s)")
                else:
                    print(f"   ❌ FAILED ({result.execution_time:.2f}s)")
                    if result.error_message:
                        print(f"      Error: {result.error_message}")
                
            except Exception as e:
                print(f"   💥 ERROR: {e}")
                self.test_results.append(TestResult(
                    test_name=test_case.name,
                    success=False,
                    execution_time=0.0,
                    actual_result={},
                    error_message=str(e),
                    validation_passed=False
                ))
        
        total_time = time.time() - start_time
        
        # Generate comprehensive summary
        summary = self._generate_test_summary(passed_tests, total_tests, total_time)
        
        print(f"\n" + "=" * 50)
        print(f"🏁 Test Suite Complete")
        print(f"✅ Passed: {passed_tests}/{total_tests} ({passed_tests/total_tests:.1%})")
        print(f"⏱️ Total time: {total_time:.2f}s")
        print(f"=" * 50)
        
        return summary
    
    async def _run_single_test(self, test_case: TestCase) -> TestResult:
        """Run a single test case.
        
        Args:
            test_case: The test case to execute
            
        Returns:
            Test result with execution details
        """
        start_time = time.time()
        
        try:
            # Setup if needed
            if test_case.setup_function:
                test_case.setup_function()
            
            # Execute the test task
            if self.use_mock:
                # Use mock execution for unit testing
                result = await self._mock_execute_task(test_case.task)
            else:
                # Use real browser execution
                result = await self.browser.execute_complex_task(test_case.task)
            
            execution_time = time.time() - start_time
            
            # Validate result
            validation_passed = True
            if test_case.validation_function:
                validation_passed = test_case.validation_function(result)
            else:
                # Default validation
                validation_passed = self._default_validation(test_case, result)
            
            return TestResult(
                test_name=test_case.name,
                success=result.get('success', False),
                execution_time=execution_time,
                actual_result=result,
                validation_passed=validation_passed,
                performance_metrics=result.get('performance_metrics', {})
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return TestResult(
                test_name=test_case.name,
                success=False,
                execution_time=execution_time,
                actual_result={},
                error_message=str(e),
                validation_passed=False
            )
    
    async def _mock_execute_task(self, task: str) -> Dict[str, Any]:
        """Mock task execution for unit testing.
        
        Args:
            task: Task to mock
            
        Returns:
            Mock result
        """
        # Simulate processing time
        await asyncio.sleep(0.1)
        
        # Return mock success result
        return {
            "success": True,
            "task_id": "mock_task_001",
            "execution_summary": {"output": f"Mock execution of: {task}"},
            "reasoning_traces": ["Mock reasoning trace"],
            "performance_metrics": {"execution_time": 0.1},
            "learned_patterns": ["mock_pattern"]
        }
    
    def _default_validation(self, test_case: TestCase, result: Dict[str, Any]) -> bool:
        """Default validation logic for test results.
        
        Args:
            test_case: The test case
            result: Execution result
            
        Returns:
            True if validation passes
        """
        # Check expected success matches actual
        expected_success = test_case.expected_success
        actual_success = result.get('success', False)
        
        if expected_success != actual_success:
            return False
        
        # Check for required capabilities (basic check)
        if test_case.expected_capabilities:
            # This would check if the system demonstrated the expected capabilities
            # For now, just check that we have some output
            return bool(result.get('execution_summary', {}).get('output'))
        
        return True
    
    def _generate_test_summary(self, passed_tests: int, total_tests: int, 
                             total_time: float) -> Dict[str, Any]:
        """Generate comprehensive test summary.
        
        Args:
            passed_tests: Number of tests that passed
            total_tests: Total number of tests
            total_time: Total execution time
            
        Returns:
            Test summary dictionary
        """
        summary = {
            "test_session": {
                "timestamp": time.time(),
                "config": {
                    "model": self.config.model.model_name,
                    "execution_mode": self.config.execution_mode.value,
                    "use_mock": self.use_mock
                },
                "results": {
                    "total_tests": total_tests,
                    "passed_tests": passed_tests,
                    "failed_tests": total_tests - passed_tests,
                    "success_rate": passed_tests / total_tests,
                    "total_time": total_time,
                    "average_time": total_time / total_tests
                },
                "detailed_results": [
                    {
                        "test_name": result.test_name,
                        "success": result.success,
                        "execution_time": result.execution_time,
                        "validation_passed": result.validation_passed,
                        "error": result.error_message
                    }
                    for result in self.test_results
                ],
                "performance_analysis": self._analyze_performance(),
                "capability_coverage": self._analyze_capability_coverage()
            }
        }
        
        return summary
    
    def _analyze_performance(self) -> Dict[str, Any]:
        """Analyze performance across all test results.
        
        Returns:
            Performance analysis
        """
        if not self.test_results:
            return {}
        
        execution_times = [r.execution_time for r in self.test_results if r.success]
        
        if not execution_times:
            return {"message": "No successful tests to analyze"}
        
        return {
            "average_execution_time": sum(execution_times) / len(execution_times),
            "min_execution_time": min(execution_times),
            "max_execution_time": max(execution_times),
            "total_successful_tests": len(execution_times)
        }
    
    def _analyze_capability_coverage(self) -> Dict[str, Any]:
        """Analyze which capabilities were tested and passed.
        
        Returns:
            Capability coverage analysis
        """
        tested_capabilities = set()
        passed_capabilities = set()
        
        for test_case in self.test_cases:
            tested_capabilities.update(test_case.expected_capabilities)
            
            # Find corresponding result
            result = next((r for r in self.test_results if r.test_name == test_case.name), None)
            if result and result.success and result.validation_passed:
                passed_capabilities.update(test_case.expected_capabilities)
        
        return {
            "total_capabilities": len(tested_capabilities),
            "passed_capabilities": len(passed_capabilities),
            "coverage_rate": len(passed_capabilities) / len(tested_capabilities) if tested_capabilities else 0,
            "tested_capabilities": list(tested_capabilities),
            "passed_capabilities": list(passed_capabilities),
            "failed_capabilities": list(tested_capabilities - passed_capabilities)
        }
    
    def export_test_results(self, output_path: Path):
        """Export test results to a JSON file.
        
        Args:
            output_path: Path to save the results
        """
        try:
            summary = self._generate_test_summary(
                sum(1 for r in self.test_results if r.success and r.validation_passed),
                len(self.test_results),
                sum(r.execution_time for r in self.test_results)
            )
            
            with open(output_path, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            print(f"📁 Test results exported to: {output_path}")
            
        except Exception as e:
            print(f"❌ Export failed: {e}")
    
    def enable_mock_mode(self):
        """Enable mock mode for unit testing."""
        self.use_mock = True
    
    def disable_mock_mode(self):
        """Disable mock mode for integration testing."""
        self.use_mock = False


class UnitTestSuite(unittest.TestCase):
    """Unit test suite for individual components."""
    
    def setUp(self):
        """Setup for unit tests."""
        self.config = HybridBrowserConfig()
        
    def test_config_validation(self):
        """Test configuration validation."""
        issues = self.config.validate()
        # Should have some issues with default config
        self.assertIsInstance(issues, list)
    
    def test_model_config_creation(self):
        """Test model configuration creation."""
        model_config = self.config.model
        self.assertIsNotNone(model_config.model_name)
        self.assertIsNotNone(model_config.provider)
    
    def test_tool_registry_initialization(self):
        """Test tool registry initialization."""
        with patch('qutebrowser.api.hybrid_langchain_bridge.HybridLangChainBridge'):
            with patch('langchain_anthropic.ChatAnthropic'):
                bridge = Mock()
                model = Mock()
                
                tool_registry = HybridToolRegistry(bridge, model)
                tools = tool_registry.get_tools()
                
                self.assertEqual(len(tools), 5)  # 5 tool clusters
                self.assertIn("browser_planning", [tool.name for tool in tools])
    
    def test_memory_system_initialization(self):
        """Test memory system initialization."""
        memory = HybridReActMemory(memory_limit=100)
        self.assertIsNotNone(memory.conversation_memory)
        self.assertEqual(len(memory.working_memory), 0)
    
    def test_error_recovery_initialization(self):
        """Test error recovery system initialization."""
        with patch('langchain_anthropic.ChatAnthropic'):
            model = Mock()
            error_recovery = HybridErrorRecovery(model)
            self.assertIsNotNone(error_recovery.error_database)


async def run_comprehensive_tests(config_preset: str = "default", use_mock: bool = False):
    """Run comprehensive test suite.
    
    Args:
        config_preset: Configuration preset for testing
        use_mock: Whether to use mock execution
    """
    framework = HybridBrowserTestFramework(config_preset)
    
    if use_mock:
        framework.enable_mock_mode()
        print("🔧 Running tests in mock mode")
    else:
        print("🌐 Running tests with real browser integration")
    
    try:
        results = await framework.run_all_tests()
        
        # Export results
        results_path = Path("hybrid_browser_test_results.json")
        framework.export_test_results(results_path)
        
        return results
        
    except KeyboardInterrupt:
        print("\n🛑 Tests interrupted by user")
    except Exception as e:
        print(f"\n💥 Test suite failed: {e}")
        raise


def run_unit_tests():
    """Run unit tests."""
    print("🧪 Running Unit Test Suite")
    unittest.main(argv=[''], exit=False, verbosity=2)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hybrid Browser Test Framework")
    parser.add_argument("--type", choices=["unit", "integration", "all"], 
                       default="all", help="Type of tests to run")
    parser.add_argument("--config", choices=["default", "performance", "accuracy", "safety", "debug"],
                       default="debug", help="Configuration preset")
    parser.add_argument("--mock", action="store_true", help="Use mock execution")
    
    args = parser.parse_args()
    
    if args.type in ["unit", "all"]:
        run_unit_tests()
    
    if args.type in ["integration", "all"]:
        asyncio.run(run_comprehensive_tests(args.config, args.mock))
