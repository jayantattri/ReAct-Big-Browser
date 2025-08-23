# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hybrid Autonomous Browser API.

This package provides a cutting-edge autonomous browser that combines modern reasoning
models (DeepSeek-R1, Claude-3.5-Sonnet, o1) with ReAct agent patterns and Big Tool
technique, integrated deeply with Qutebrowser.

The hybrid approach leverages internal Chain-of-Thought reasoning for planning and
ReAct patterns for external tool interaction, representing the current state-of-the-art
in autonomous browser agents.

Core Components:
    - HybridLangChainBridge: Enhanced Qutebrowser integration with reasoning context
    - HybridBigTools: 5 sophisticated tool clusters for browser automation
    - HybridAutonomousBrowser: Main agent combining reasoning with ReAct execution
    - HybridErrorRecovery: Advanced error recovery with modern reasoning
    - HybridReActMemory: Learning and adaptation memory system
    - HybridConfig: Comprehensive configuration management

Example Usage:
    ```python
    from qutebrowser.api import HybridAutonomousBrowser
    
    # Initialize hybrid browser
    browser = HybridAutonomousBrowser(
        model_type="claude-3-5-sonnet-20241022",
        execution_mode="autonomous"
    )
    
    # Execute complex task
    result = await browser.execute_complex_task(
        "Research the top 3 AI coding assistants and compare their features"
    )
    
    # Start interactive session
    browser.start_interactive_session()
    ```

Key Features:
    - Deep Strategic Thinking: Plan complex multi-step browsing workflows intelligently
    - Adaptive Execution: Adjust plans based on real-world browser feedback
    - Intelligent Error Recovery: Reason about failures and find creative solutions
    - Pattern Learning: Improve performance based on successful/failed experiences
    - Complex Task Handling: Handle requests requiring multi-site research and analysis
    - Self-Optimization: Continuously improve execution efficiency and success rates

Architecture Advantages:
    - Best of both worlds: Modern reasoning + proven ReAct patterns
    - Strategic intelligence: Deep planning before execution
    - Adaptive execution: Real-time strategy adjustment
    - Learning capability: Continuous improvement from experience
    - Error resilience: Intelligent recovery from failures
    - Future-proof: Can easily integrate newer reasoning models
"""

from .hybrid_autonomous_browser import HybridAutonomousBrowser, ExecutionMode, TaskComplexity
from .hybrid_langchain_bridge import HybridLangChainBridge
from .hybrid_big_tools import (
    HybridToolRegistry,
    BrowserPlanningTool,
    BrowserNavigationTool, 
    BrowserInteractionTool,
    BrowserAnalysisTool,
    BrowserAutomationTool
)
from .hybrid_error_recovery import HybridErrorRecovery, ErrorCategory, RecoveryStrategy
from .hybrid_memory_system import HybridReActMemory, WorkflowPatternDatabase
from .hybrid_config import (
    HybridBrowserConfig,
    ConfigManager,
    ModelProvider,
    load_config,
    save_config
)
from .ollama_provider import (
    OllamaManager,
    OllamaProvider,
    create_ollama_model,
    setup_ollama_environment,
    list_available_models,
    get_best_available_model
)
from .model_management import (
    ModelManager,
    quick_model_test,
    print_model_status
)

__version__ = "1.0.0"
__author__ = "Hybrid Autonomous Browser Project"

__all__ = [
    # Main browser class
    "HybridAutonomousBrowser",
    
    # Core components
    "HybridLangChainBridge",
    "HybridToolRegistry",
    "HybridErrorRecovery", 
    "HybridReActMemory",
    
    # Tool classes
    "BrowserPlanningTool",
    "BrowserNavigationTool",
    "BrowserInteractionTool", 
    "BrowserAnalysisTool",
    "BrowserAutomationTool",
    
    # Configuration
    "HybridBrowserConfig",
    "ConfigManager",
    "ModelProvider",
    "load_config",
    "save_config",
    
    # Memory and patterns
    "WorkflowPatternDatabase",
    
    # Ollama integration
    "OllamaManager",
    "OllamaProvider", 
    "create_ollama_model",
    "setup_ollama_environment",
    "list_available_models",
    "get_best_available_model",
    
    # Model management
    "ModelManager",
    "quick_model_test",
    "print_model_status",
    
    # Enums
    "ExecutionMode",
    "TaskComplexity",
    "ErrorCategory",
    "RecoveryStrategy"
]