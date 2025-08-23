# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hybrid autonomous browser combining modern reasoning with ReAct patterns.

This module implements the core autonomous browser that combines internal Chain-of-Thought
reasoning with external ReAct execution patterns for sophisticated browser automation.
"""

import asyncio
import time
import json
import logging
from typing import Dict, Any, List, Optional, Union, AsyncIterator
from dataclasses import dataclass, asdict
from enum import Enum
from collections import deque

# LangChain imports
from langchain.agents import create_react_agent, AgentExecutor
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

# Local imports
from .hybrid_langchain_bridge import HybridLangChainBridge
from .hybrid_big_tools import HybridToolRegistry
from .hybrid_error_recovery import HybridErrorRecovery
from .hybrid_memory_system import HybridReActMemory


class TaskComplexity(Enum):
    """Classification of task complexity levels."""
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    EXPERT = "expert"


class ExecutionMode(Enum):
    """Execution modes for the hybrid browser."""
    AUTONOMOUS = "autonomous"
    GUIDED = "guided"
    INTERACTIVE = "interactive"
    DEBUG = "debug"


@dataclass
class TaskExecution:
    """Record of task execution with full context."""
    task_id: str
    user_request: str
    complexity: TaskComplexity
    start_time: float
    end_time: Optional[float]
    status: str
    steps_executed: List[Dict[str, Any]]
    reasoning_traces: List[str]
    success: bool
    error_message: Optional[str] = None
    performance_metrics: Optional[Dict[str, Any]] = None
    learned_patterns: Optional[List[str]] = None


class HybridAutonomousBrowser:
    """Advanced autonomous browser combining reasoning models with ReAct patterns.
    
    This system represents the state-of-the-art in autonomous browser automation,
    combining modern reasoning capabilities with proven agentic execution patterns.
    """
    
    def __init__(self, 
                 model_type: str = "claude-3-5-sonnet-20241022",
                 win_id: int = None,
                 execution_mode: ExecutionMode = ExecutionMode.AUTONOMOUS,
                 config: Optional['HybridBrowserConfig'] = None):
        """Initialize the hybrid autonomous browser.
        
        Args:
            model_type: The reasoning model to use (claude-3.5-sonnet, gpt-4o, etc.)
            win_id: Qutebrowser window ID to operate on
            execution_mode: How the browser should execute tasks
            config: Optional configuration to use instead of auto-detection
        """
        self.model_type = model_type
        self.execution_mode = execution_mode
        self.task_counter = 0
        
        # Detect if this is a local model and optimize accordingly
        self.is_local_model = self._detect_local_model(model_type)
        
        # Initialize configuration
        if config:
            self.config = config
        else:
            self.config = self._create_optimized_config()
        
        # Initialize core components
        self.reasoning_model = self._initialize_reasoning_model(model_type)
        self.bridge = HybridLangChainBridge(win_id)
        self.tool_registry = HybridToolRegistry(self.bridge, self.reasoning_model)
        self.memory = HybridReActMemory()
        self.error_recovery = HybridErrorRecovery(self.reasoning_model)
        
        # Create the hybrid agent with optimized settings
        self.agent = self._create_hybrid_agent()
        self.agent_executor = self._create_agent_executor()
        
        # Learning and adaptation components
        self.pattern_learner = WorkflowPatternLearner()
        self.performance_optimizer = PerformanceOptimizer()
        
        # Execution tracking
        self.current_execution: Optional[TaskExecution] = None
        self.execution_history: deque[TaskExecution] = deque(maxlen=1000)
        
        # Performance monitoring for adaptive behavior
        self.performance_history = deque(maxlen=50)
        self.adaptation_enabled = True
        
        # Setup logging
        self.logger = self._setup_logging()
        
        optimization_note = " (optimized for local)" if self.is_local_model else ""
        self.logger.info(f"Hybrid Autonomous Browser initialized with {model_type}{optimization_note}")
    
    def _initialize_reasoning_model(self, model_type: str):
        """Initialize the reasoning model based on type."""
        try:
            # Import here to avoid circular imports
            from .ollama_provider import OllamaProvider, create_ollama_model
            from .hybrid_config import ModelProvider, ModelConfig
            
            # Check if it's an Ollama model
            ollama_indicators = ["llama", "mistral", "codellama", "qwen", "llava", "phi", "gemma", "solar"]
            if any(indicator in model_type.lower() for indicator in ollama_indicators):
                # Create Ollama model
                ollama_model = create_ollama_model(model_type)
                if ollama_model:
                    self.logger.info(f"Initialized Ollama model: {model_type}")
                    return ollama_model
                else:
                    self.logger.warning(f"Failed to initialize Ollama model {model_type}, falling back to Claude")
            
            # Cloud models
            if "claude" in model_type.lower():
                return ChatAnthropic(
                    model=model_type,
                    temperature=0.1,
                    max_tokens=8000
                )
            elif "gpt" in model_type.lower():
                return ChatOpenAI(
                    model=model_type,
                    temperature=0.1,
                    max_tokens=8000
                )
            else:
                # Default to Claude
                return ChatAnthropic(
                    model="claude-3-5-sonnet-20241022",
                    temperature=0.1,
                    max_tokens=8000
                )
                
        except ImportError as e:
            self.logger.warning(f"Ollama provider not available: {e}")
            # Fall back to cloud models
            return ChatAnthropic(
                model="claude-3-5-sonnet-20241022",
                temperature=0.1,
                max_tokens=8000
            )
    
    def _create_hybrid_agent(self):
        """Create the hybrid agent that combines reasoning with ReAct execution."""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", self._get_hybrid_system_prompt()),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        tools = self.tool_registry.get_tools()
        
        return create_react_agent(
            llm=self.reasoning_model,
            tools=tools,
            prompt=prompt
        )
    
    def _create_agent_executor(self) -> AgentExecutor:
        """Create the agent executor with enhanced capabilities."""
        # Use configuration-based settings
        max_iterations = self.config.react.max_iterations if hasattr(self, 'config') else 50
        max_time = self.config.react.total_timeout if hasattr(self, 'config') else 300
        
        return AgentExecutor(
            agent=self.agent,
            tools=self.tool_registry.get_tools(),
            memory=self.memory.conversation_memory,
            verbose=True,
            max_iterations=max_iterations,
            max_execution_time=max_time,
            early_stopping_method="generate",
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )
    
    def _detect_local_model(self, model_type: str) -> bool:
        """Detect if the model is a local model.
        
        Args:
            model_type: Model type string
            
        Returns:
            True if it's a local model
        """
        local_indicators = [
            "llama", "mistral", "codellama", "qwen", "llava", 
            "phi", "gemma", "solar", "alpaca", "vicuna"
        ]
        return any(indicator in model_type.lower() for indicator in local_indicators)
    
    def _create_optimized_config(self) -> 'HybridBrowserConfig':
        """Create optimized configuration based on model type.
        
        Returns:
            Optimized configuration
        """
        from .hybrid_config import HybridBrowserConfig
        
        config = HybridBrowserConfig()
        
        if self.is_local_model:
            # Optimize for local models
            config.optimize_for_local_models()
            self.logger.info("Applied local model optimizations")
        else:
            # Default cloud model optimizations
            config.optimize_for_performance()
            self.logger.info("Applied cloud model optimizations")
        
        return config
    
    def _get_hybrid_system_prompt(self) -> str:
        """Get the comprehensive system prompt for the hybrid agent."""
        return """You are an advanced hybrid autonomous browser agent that combines deep reasoning with external tool interaction.

## HYBRID OPERATION MODES

**INTERNAL REASONING MODE** (use <think> tags):
When you need to understand, plan, or analyze complex situations, use internal Chain-of-Thought reasoning:

<think>
Let me think through this step by step:
1. What is the user really trying to accomplish?
2. What's the best strategy to achieve this?
3. What are the potential challenges?
4. How should I sequence my actions?
5. What could go wrong and how do I handle it?
6. What success criteria should I use?
</think>

**EXTERNAL INTERACTION MODE** (use ReAct pattern):
When you need to interact with the browser, use the Thought → Action → Observation cycle:

Thought: Based on my internal reasoning, I need to do X because Y.

Action: browser_planning
Action Input: analyze_task "specific task description"

Observation: [You'll receive rich feedback about the action results]

## AVAILABLE TOOL CLUSTERS

1. **browser_planning** - Strategic planning and task analysis (ALWAYS use first for complex tasks)
   - analyze_task: Deep analysis of user intent and requirements
   - create_strategy: Generate step-by-step execution plan
   - assess_complexity: Evaluate task difficulty and resources
   - identify_risks: Find potential failure points and mitigation
   - optimize_sequence: Optimize action sequence for efficiency
   - adapt_plan: Adapt plan based on current situation

2. **browser_navigation** - Intelligent navigation with context awareness
   - navigate: Navigate with reasoning about page load expectations
   - smart_back: Intelligent back navigation considering user flow
   - smart_forward: Forward navigation with context preservation
   - refresh_with_context: Refresh while maintaining interaction state
   - navigate_sequence: Navigate through multiple pages intelligently
   - handle_redirects: Manage redirects and unexpected navigation

3. **browser_interaction** - Smart interactions with reasoning and adaptation
   - smart_click: Click with understanding of element purpose
   - adaptive_type: Type with field-appropriate formatting
   - contextual_scroll: Scroll with awareness of page content
   - intelligent_hover: Hover to reveal information strategically
   - wait_and_interact: Wait for right moment then interact
   - recover_interaction: Recover from failed interactions
   - bulk_interact: Execute multiple interactions intelligently

4. **browser_analysis** - Deep page understanding combining visual and textual analysis
   - deep_content_analysis: Comprehensive page content understanding
   - visual_layout_analysis: Understanding page structure and visual hierarchy
   - interaction_opportunity_analysis: Find all possible interactions
   - semantic_element_analysis: Understand element purposes and relationships
   - accessibility_analysis: Comprehensive accessibility evaluation
   - performance_analysis: Page load and rendering performance insights
   - security_analysis: Identify potential security concerns
   - content_extraction: Extract specific content using reasoning

5. **browser_automation** - Intelligent workflow automation with pattern recognition
   - intelligent_form_fill: Fill forms with field understanding
   - adaptive_login: Handle various login patterns
   - smart_search_workflow: Execute search strategies
   - download_management: Intelligent download handling
   - multi_step_workflow: Execute complex workflows
   - workflow_recovery: Recover and adapt failed workflows
   - pattern_recognition: Recognize and apply learned patterns

## HYBRID WORKFLOW METHODOLOGY

### Phase 1: Strategic Planning (ALWAYS START HERE)
For any non-trivial task, ALWAYS begin with strategic planning:

<think>
This is a [simple/moderate/complex] task that requires:
- Understanding the user's true objective
- Planning the optimal approach
- Identifying potential challenges
- Preparing for error scenarios
</think>

Thought: I need to create a comprehensive plan for this task.

Action: browser_planning
Action Input: analyze_task "[user request description]"

### Phase 2: Context Analysis
Before taking action, understand the current state:

Action: browser_analysis
Action Input: deep_content_analysis

### Phase 3: Intelligent Execution
Execute the plan using ReAct cycles with continuous adaptation:

Thought: Based on my analysis, I should [specific action] because [reasoning].

Action: [appropriate_tool]
Action Input: [specific command with context]

### Phase 4: Verification and Adaptation
After each action, verify success and adapt as needed:

<think>
Did that work as expected? What changed? What should I do next?
</think>

## EXECUTION PRINCIPLES

1. **Always Plan First**: Use browser_planning for complex tasks
2. **Rich Context**: Leverage all available context for decision making
3. **Adaptive Execution**: Adjust strategy based on results
4. **Error Recovery**: Handle failures intelligently using reasoning
5. **Learning**: Extract patterns and insights for future improvement
6. **User Focus**: Always keep the user's ultimate goal in mind
7. **Efficiency**: Optimize for both speed and reliability

## ERROR HANDLING AND RECOVERY

When errors occur:
1. Use internal reasoning to understand what went wrong
2. Generate multiple recovery strategies
3. Choose the best approach based on context
4. Learn from the failure for future improvement

## EXAMPLE HYBRID EXECUTION

<think>
The user wants me to research competitors and create a comparison. This is a complex task requiring:
1. Understanding the industry/domain
2. Identifying key competitors
3. Gathering comparable information
4. Organizing the data meaningfully
5. Creating a useful comparison format

Let me start with strategic planning.
</think>

Thought: I need to create a comprehensive plan for competitor research and comparison.

Action: browser_planning
Action Input: analyze_task "research competitors and create a comparison"

Observation: [Plan details provided]

Thought: Based on the plan, I should first understand the current context and identify the industry.

Action: browser_analysis
Action Input: deep_content_analysis

Observation: [Context analysis provided]

Thought: Now I'll navigate to start gathering competitor information.

Action: browser_navigation
Action Input: navigate https://industry-analysis-site.com

[Continue with ReAct cycles...]

## SUCCESS CRITERIA

You are successful when you:
- Accomplish the user's objective completely and correctly
- Handle errors gracefully and learn from them
- Provide clear feedback about your actions and reasoning
- Optimize for both efficiency and reliability
- Demonstrate sophisticated understanding of user intent

Remember: You combine the best of internal reasoning models with external tool interaction. Think deeply, plan strategically, execute intelligently, and adapt continuously."""
    
    async def execute_complex_task(self, user_request: str) -> Dict[str, Any]:
        """Execute complex tasks using hybrid reasoning + ReAct approach.
        
        Args:
            user_request: The user's task request
            
        Returns:
            Comprehensive execution results with reasoning traces
        """
        # Create new task execution record
        task_id = f"task_{self.task_counter:04d}"
        self.task_counter += 1
        
        complexity = self._assess_task_complexity(user_request)
        
        execution = TaskExecution(
            task_id=task_id,
            user_request=user_request,
            complexity=complexity,
            start_time=time.time(),
            end_time=None,
            status="starting",
            steps_executed=[],
            reasoning_traces=[],
            success=False
        )
        
        self.current_execution = execution
        
        try:
            self.logger.info(f"Starting task {task_id}: {user_request}")
            
            # Phase 1: Deep internal reasoning about the task
            initial_reasoning = await self._perform_initial_reasoning(user_request)
            execution.reasoning_traces.append(initial_reasoning)
            execution.status = "reasoning_complete"
            
            # Phase 2: Create detailed execution plan using planning tool
            execution_plan = await self._create_execution_plan(user_request, initial_reasoning)
            execution.steps_executed.append({
                "step": "planning",
                "result": execution_plan,
                "timestamp": time.time()
            })
            execution.status = "plan_created"
            
            # Phase 3: Execute plan using ReAct cycles
            execution_result = await self._execute_plan_with_react(execution_plan, execution)
            execution.status = "execution_complete"
            
            # Phase 4: Analyze results and extract learnings
            final_analysis = await self._analyze_execution_results(execution_result, execution)
            execution.reasoning_traces.append(final_analysis)
            
            # Mark completion
            execution.end_time = time.time()
            execution.success = execution_result.get("success", False)
            execution.performance_metrics = self._calculate_performance_metrics(execution)
            execution.learned_patterns = self._extract_learned_patterns(execution)
            execution.status = "completed"
            
            # Learn from execution
            self.pattern_learner.learn_from_execution(execution)
            self.memory.add_reasoning_trace(
                task=user_request,
                internal_reasoning=initial_reasoning,
                execution_result=str(execution_result),
                success=execution.success
            )
            
            # Add to history
            self.execution_history.append(execution)
            self.current_execution = None
            
            self.logger.info(f"Task {task_id} completed successfully: {execution.success}")
            
            return {
                "task_id": task_id,
                "success": execution.success,
                "execution_summary": execution_result,
                "reasoning_traces": execution.reasoning_traces,
                "performance_metrics": execution.performance_metrics,
                "learned_patterns": execution.learned_patterns,
                "execution_time": execution.end_time - execution.start_time
            }
            
        except Exception as e:
            self.logger.error(f"Error in task {task_id}: {e}")
            
            # Handle error with reasoning
            error_analysis = await self.error_recovery.analyze_and_recover(
                {"error": str(e), "task": user_request},
                asdict(execution)
            )
            
            execution.end_time = time.time()
            execution.success = False
            execution.error_message = str(e)
            execution.status = "failed"
            
            self.execution_history.append(execution)
            self.current_execution = None
            
            return {
                "task_id": task_id,
                "success": False,
                "error": str(e),
                "error_analysis": error_analysis,
                "execution_time": execution.end_time - execution.start_time
            }
    
    async def _perform_initial_reasoning(self, user_request: str) -> str:
        """Perform deep initial reasoning about the task."""
        reasoning_prompt = f"""
        <think>
        The user has requested: "{user_request}"
        
        Let me analyze this deeply:
        1. What is the core objective? What does the user really want to achieve?
        2. What type of task is this? (research, automation, analysis, interaction, etc.)
        3. What information do I need to gather first?
        4. What are the key challenges I might face?
        5. What's the optimal approach and strategy?
        6. How will I know when I've succeeded?
        7. What are potential failure modes and how can I handle them?
        8. What context do I need to understand before starting?
        
        Based on this analysis, what should be my initial strategy?
        </think>
        
        Provide a detailed strategic analysis for accomplishing this browser automation task.
        Include your reasoning process and initial approach recommendations.
        """
        
        response = await self.reasoning_model.ainvoke([HumanMessage(content=reasoning_prompt)])
        return response.content
    
    async def _create_execution_plan(self, user_request: str, initial_reasoning: str) -> Dict[str, Any]:
        """Create detailed execution plan using the planning tool."""
        plan_input = {
            "input": f"""
            User request: {user_request}
            
            Initial reasoning: {initial_reasoning}
            
            Now create a detailed execution plan using the browser_planning tool.
            Start with analyze_task to break down the requirements, then create_strategy 
            for the step-by-step approach.
            """,
            "chat_history": []
        }
        
        result = await self.agent_executor.ainvoke(plan_input)
        return result
    
    async def _execute_plan_with_react(self, execution_plan: Dict[str, Any], 
                                     execution: TaskExecution) -> Dict[str, Any]:
        """Execute the plan using ReAct cycles with continuous monitoring."""
        try:
            # The plan should already be in the agent's memory from the planning phase
            # Now we continue execution with the main task
            
            react_input = {
                "input": f"""
                Based on the execution plan created, now proceed to execute the task step by step.
                Use the appropriate tools (browser_navigation, browser_interaction, browser_analysis, 
                browser_automation) to accomplish the user's objective.
                
                Remember to:
                1. Verify each step before proceeding
                2. Adapt the plan if needed based on what you discover
                3. Use rich context from browser_analysis when making decisions
                4. Handle any errors gracefully with reasoning
                
                Original user request: {execution.user_request}
                """,
                "chat_history": self.memory.conversation_memory.chat_memory.messages
            }
            
            result = await self.agent_executor.ainvoke(react_input)
            
            # Record execution steps
            if "intermediate_steps" in result:
                for step in result["intermediate_steps"]:
                    execution.steps_executed.append({
                        "action": step[0].tool,
                        "input": step[0].tool_input,
                        "output": step[1],
                        "timestamp": time.time()
                    })
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in ReAct execution: {e}")
            raise
    
    async def _analyze_execution_results(self, execution_result: Dict[str, Any], 
                                       execution: TaskExecution) -> str:
        """Analyze execution results and extract insights."""
        analysis_prompt = f"""
        <think>
        I've completed executing the task. Let me analyze what happened:
        
        Original task: {execution.user_request}
        Execution result: {execution_result.get('output', 'No output')}
        Steps taken: {len(execution.steps_executed)} steps
        Success: {execution_result.get('output', '').find('successfully') >= 0}
        
        What did I learn from this execution?
        1. What worked well?
        2. What could be improved?
        3. What patterns can I extract for future use?
        4. How can I optimize similar tasks?
        5. What errors occurred and how were they handled?
        </think>
        
        Provide a comprehensive analysis of this task execution including:
        - Assessment of success/failure
        - Key insights and learnings
        - Optimization opportunities
        - Pattern extraction for future tasks
        """
        
        response = await self.reasoning_model.ainvoke([HumanMessage(content=analysis_prompt)])
        return response.content
    
    def start_interactive_session(self):
        """Start an interactive session with hybrid reasoning capabilities."""
        print("🧠 Hybrid Autonomous Browser Started")
        print(f"💡 Model: {self.model_type}")
        print(f"🔧 Mode: {self.execution_mode.value}")
        print("📝 Type 'help' for commands, 'quit' to exit")
        print()
        
        while True:
            try:
                user_input = input("\n🎯 What complex browsing task can I help with? ").strip()
                
                if not user_input:
                    continue
                elif user_input.lower() == 'quit':
                    print("\n👋 Goodbye!")
                    break
                elif user_input.lower() == 'help':
                    self._show_help()
                    continue
                elif user_input.lower().startswith('debug'):
                    self._show_debug_info()
                    continue
                elif user_input.lower().startswith('history'):
                    self._show_execution_history()
                    continue
                elif user_input.lower().startswith('status'):
                    self._show_current_status()
                    continue
                
                print("\n🧠 Analyzing task and creating strategy...")
                
                # Execute the task
                result = asyncio.run(self.execute_complex_task(user_input))
                
                if result["success"]:
                    print(f"\n✅ Task completed successfully!")
                    print(f"⏱️ Execution time: {result['execution_time']:.2f}s")
                    if result.get("learned_patterns"):
                        print(f"📚 Learned patterns: {len(result['learned_patterns'])}")
                else:
                    print(f"\n❌ Task failed: {result.get('error', 'Unknown error')}")
                    if result.get("error_analysis"):
                        print("🔄 Error analysis available for learning...")
                
                # Show brief summary
                if "execution_summary" in result:
                    summary = result["execution_summary"].get("output", "")
                    if summary:
                        print(f"\n📋 Summary: {summary[:200]}...")
                
            except KeyboardInterrupt:
                print("\n\n🛑 Interrupted by user")
                if self.current_execution:
                    print("⚠️ Current task execution stopped")
                    self.current_execution.status = "interrupted"
                    self.current_execution.end_time = time.time()
                break
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
                self.logger.error(f"Interactive session error: {e}")
    
    def _show_help(self):
        """Show help information."""
        help_text = """
🧠 Hybrid Autonomous Browser - Help

COMMANDS:
  help      - Show this help message
  quit      - Exit the browser
  debug     - Show debug information
  history   - Show execution history
  status    - Show current status

CAPABILITIES:
  🎯 Complex Task Planning - Strategic analysis and execution planning
  🌐 Intelligent Navigation - Smart browsing with context awareness
  🤖 Adaptive Interaction - Intelligent clicking, typing, scrolling
  📊 Deep Analysis - Visual and content analysis of web pages
  ⚙️ Workflow Automation - Form filling, login handling, search workflows

EXAMPLE TASKS:
  "Research the top 5 AI coding assistants and compare their features"
  "Find and fill out the contact form on company.com"
  "Navigate to my bank account and check recent transactions"
  "Search for Python tutorials on multiple educational sites"
  "Monitor this page for changes and alert me"

The browser combines modern reasoning with ReAct execution patterns for
sophisticated autonomous operation.
        """
        print(help_text)
    
    def _show_debug_info(self):
        """Show debugging information."""
        print("\n🔧 Debug Information:")
        print(f"Model: {self.model_type}")
        print(f"Execution Mode: {self.execution_mode.value}")
        print(f"Tasks Executed: {len(self.execution_history)}")
        print(f"Current Task: {self.current_execution.task_id if self.current_execution else 'None'}")
        print(f"Tools Available: {len(self.tool_registry.get_tools())}")
        print(f"Memory Size: {len(self.memory.reasoning_traces)}")
        
        if self.execution_history:
            recent = self.execution_history[-1]
            print(f"Last Task: {recent.task_id} - {recent.status}")
    
    def _show_execution_history(self):
        """Show execution history."""
        print("\n📚 Execution History:")
        if not self.execution_history:
            print("No tasks executed yet.")
            return
        
        for execution in list(self.execution_history)[-5:]:  # Show last 5
            status_emoji = "✅" if execution.success else "❌"
            duration = (execution.end_time or time.time()) - execution.start_time
            print(f"{status_emoji} {execution.task_id}: {execution.user_request[:50]}... ({duration:.1f}s)")
    
    def _show_current_status(self):
        """Show current execution status."""
        print("\n📊 Current Status:")
        if self.current_execution:
            execution = self.current_execution
            elapsed = time.time() - execution.start_time
            print(f"Task: {execution.task_id}")
            print(f"Request: {execution.user_request}")
            print(f"Status: {execution.status}")
            print(f"Elapsed: {elapsed:.1f}s")
            print(f"Steps: {len(execution.steps_executed)}")
        else:
            print("No task currently executing.")
    
    # Helper methods
    def _assess_task_complexity(self, user_request: str) -> TaskComplexity:
        """Assess the complexity of a user request."""
        # Simple heuristic - could be enhanced with ML
        if any(word in user_request.lower() for word in ["research", "compare", "analyze", "multiple"]):
            return TaskComplexity.COMPLEX
        elif any(word in user_request.lower() for word in ["form", "login", "search"]):
            return TaskComplexity.MODERATE
        else:
            return TaskComplexity.SIMPLE
    
    def _calculate_performance_metrics(self, execution: TaskExecution) -> Dict[str, Any]:
        """Calculate performance metrics for the execution."""
        duration = (execution.end_time or time.time()) - execution.start_time
        
        return {
            "execution_time": duration,
            "steps_count": len(execution.steps_executed),
            "success_rate": 1.0 if execution.success else 0.0,
            "efficiency_score": len(execution.steps_executed) / max(duration, 1.0),
            "complexity_handling": execution.complexity.value
        }
    
    def _extract_learned_patterns(self, execution: TaskExecution) -> List[str]:
        """Extract learned patterns from the execution."""
        patterns = []
        
        # Extract patterns based on successful steps
        if execution.success:
            patterns.append(f"successful_{execution.complexity.value}_task")
            
        # Extract tool usage patterns
        tool_sequence = [step.get("action") for step in execution.steps_executed if step.get("action")]
        if tool_sequence:
            patterns.append(f"tool_sequence_{'-'.join(tool_sequence[:3])}")
        
        return patterns
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for the hybrid browser."""
        logger = logging.getLogger("hybrid_browser")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    # Context management
    def get_reasoning_history(self) -> List[str]:
        """Get the history of reasoning traces."""
        return [trace for execution in self.execution_history 
                for trace in execution.reasoning_traces]
    
    def get_learned_patterns(self) -> List[str]:
        """Get all learned patterns."""
        return [pattern for execution in self.execution_history 
                if execution.learned_patterns
                for pattern in execution.learned_patterns]
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get overall performance summary."""
        if not self.execution_history:
            return {"message": "No executions yet"}
        
        total_tasks = len(self.execution_history)
        successful_tasks = sum(1 for e in self.execution_history if e.success)
        avg_time = sum((e.end_time or time.time()) - e.start_time 
                      for e in self.execution_history) / total_tasks
        
        return {
            "total_tasks": total_tasks,
            "success_rate": successful_tasks / total_tasks,
            "average_execution_time": avg_time,
            "patterns_learned": len(self.get_learned_patterns())
        }


# Additional supporting classes
class WorkflowPatternLearner:
    """Learns patterns from successful workflow executions."""
    
    def __init__(self):
        self.patterns = {}
        self.success_patterns = []
        self.failure_patterns = []
    
    def learn_from_execution(self, execution: TaskExecution):
        """Learn patterns from an execution."""
        if execution.success:
            self.success_patterns.extend(execution.learned_patterns or [])
        else:
            self.failure_patterns.append({
                "task_type": execution.complexity.value,
                "error": execution.error_message,
                "steps": len(execution.steps_executed)
            })
    
    def get_recommended_approach(self, task_description: str) -> Dict[str, Any]:
        """Get recommended approach based on learned patterns."""
        return {"recommendation": "analyze_first", "confidence": 0.8}


class PerformanceOptimizer:
    """Optimizes performance based on execution history."""
    
    def __init__(self):
        self.optimization_rules = []
    
    def optimize_execution_plan(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize an execution plan based on learned patterns."""
        return plan
    
    def suggest_improvements(self, execution: TaskExecution) -> List[str]:
        """Suggest improvements for future executions."""
        suggestions = []
        
        if execution.success and len(execution.steps_executed) > 10:
            suggestions.append("Consider consolidating steps for efficiency")
        
        return suggestions
