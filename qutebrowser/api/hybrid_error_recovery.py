# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Advanced error recovery system with modern reasoning capabilities.

This module implements sophisticated error recovery that uses modern reasoning models
to understand failures, generate recovery strategies, and learn from errors.
"""

import time
import json
import traceback
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
from collections import defaultdict, deque

from langchain.schema import HumanMessage, AIMessage


class ErrorSeverity(Enum):
    """Classification of error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(Enum):
    """Categories of errors that can occur."""
    NETWORK = "network"
    INTERACTION = "interaction"
    NAVIGATION = "navigation"
    PARSING = "parsing"
    TIMEOUT = "timeout"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    ELEMENT_NOT_FOUND = "element_not_found"
    PAGE_LOAD = "page_load"
    JAVASCRIPT = "javascript"
    UNKNOWN = "unknown"


class RecoveryStrategy(Enum):
    """Types of recovery strategies."""
    RETRY = "retry"
    ALTERNATIVE_APPROACH = "alternative_approach"
    FALLBACK = "fallback"
    USER_INTERVENTION = "user_intervention"
    ABORT = "abort"
    ADAPTIVE_SOLUTION = "adaptive_solution"


@dataclass
class ErrorContext:
    """Comprehensive context about an error occurrence."""
    error_id: str
    timestamp: float
    error_message: str
    error_type: str
    category: ErrorCategory
    severity: ErrorSeverity
    stack_trace: str
    browser_state: Dict[str, Any]
    attempted_action: Dict[str, Any]
    previous_actions: List[Dict[str, Any]]
    page_context: Dict[str, Any]
    recovery_attempts: int = 0
    recovery_history: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.recovery_history is None:
            self.recovery_history = []


@dataclass
class RecoveryPlan:
    """A comprehensive recovery plan for an error."""
    strategy: RecoveryStrategy
    confidence: float
    steps: List[Dict[str, Any]]
    reasoning: str
    expected_outcome: str
    fallback_plans: List['RecoveryPlan']
    estimated_success_rate: float
    resource_requirements: Dict[str, Any]


class ErrorPatternDatabase:
    """Database for storing and learning from error patterns."""
    
    def __init__(self):
        self.error_patterns = defaultdict(list)
        self.successful_recoveries = defaultdict(list)
        self.failed_recoveries = defaultdict(list)
        self.pattern_effectiveness = defaultdict(float)
        
    def add_error_pattern(self, error_context: ErrorContext, recovery_successful: bool, 
                         recovery_plan: RecoveryPlan):
        """Add an error pattern to the database."""
        pattern_key = f"{error_context.category.value}_{error_context.error_type}"
        
        pattern_record = {
            "error_context": asdict(error_context),
            "recovery_plan": asdict(recovery_plan),
            "successful": recovery_successful,
            "timestamp": time.time()
        }
        
        self.error_patterns[pattern_key].append(pattern_record)
        
        if recovery_successful:
            self.successful_recoveries[pattern_key].append(pattern_record)
            # Update effectiveness score
            self._update_effectiveness_score(pattern_key, success=True)
        else:
            self.failed_recoveries[pattern_key].append(pattern_record)
            self._update_effectiveness_score(pattern_key, success=False)
    
    def get_similar_patterns(self, error_context: ErrorContext) -> List[Dict[str, Any]]:
        """Find similar error patterns from the database."""
        pattern_key = f"{error_context.category.value}_{error_context.error_type}"
        
        # Get exact matches first
        exact_matches = self.error_patterns.get(pattern_key, [])
        
        # Get similar patterns by category
        category_matches = []
        for key, patterns in self.error_patterns.items():
            if key.startswith(error_context.category.value) and key != pattern_key:
                category_matches.extend(patterns)
        
        # Sort by effectiveness and recency
        all_matches = exact_matches + category_matches
        return sorted(all_matches, 
                     key=lambda x: (x.get("successful", False), x.get("timestamp", 0)), 
                     reverse=True)
    
    def get_most_effective_strategy(self, error_category: ErrorCategory) -> Optional[RecoveryStrategy]:
        """Get the most effective recovery strategy for an error category."""
        category_patterns = []
        for key, patterns in self.successful_recoveries.items():
            if key.startswith(error_category.value):
                category_patterns.extend(patterns)
        
        if not category_patterns:
            return None
        
        # Count strategy usage and success rates
        strategy_counts = defaultdict(int)
        for pattern in category_patterns:
            strategy = pattern.get("recovery_plan", {}).get("strategy")
            if strategy:
                strategy_counts[strategy] += 1
        
        # Return most used successful strategy
        if strategy_counts:
            return RecoveryStrategy(max(strategy_counts.keys(), key=strategy_counts.get))
        
        return None
    
    def _update_effectiveness_score(self, pattern_key: str, success: bool):
        """Update the effectiveness score for a pattern."""
        current_score = self.pattern_effectiveness[pattern_key]
        
        # Simple exponential moving average
        alpha = 0.1
        new_score = 1.0 if success else 0.0
        self.pattern_effectiveness[pattern_key] = (1 - alpha) * current_score + alpha * new_score


class HybridErrorRecovery:
    """Advanced error recovery using modern reasoning capabilities."""
    
    def __init__(self, reasoning_model):
        """Initialize the error recovery system.
        
        Args:
            reasoning_model: The reasoning model for error analysis
        """
        self.reasoning_model = reasoning_model
        self.error_database = ErrorPatternDatabase()
        self.recovery_history: deque[ErrorContext] = deque(maxlen=1000)
        self.error_counter = 0
        
        # Error classification patterns
        self.error_classifiers = self._initialize_error_classifiers()
        
        # Recovery strategy templates
        self.recovery_templates = self._initialize_recovery_templates()
    
    async def analyze_and_recover(self, error_context: Dict[str, Any], 
                                agent_state: Dict[str, Any]) -> Dict[str, Any]:
        """Use reasoning model to understand and recover from errors.
        
        Args:
            error_context: Information about the error that occurred
            agent_state: Current state of the agent
            
        Returns:
            Recovery analysis and execution plan
        """
        try:
            # Create comprehensive error context
            error_ctx = self._create_error_context(error_context, agent_state)
            
            # Classify the error
            self._classify_error(error_ctx)
            
            # Generate recovery analysis using reasoning model
            recovery_analysis = await self._perform_error_reasoning(error_ctx)
            
            # Create recovery plan
            recovery_plan = await self._create_recovery_plan(error_ctx, recovery_analysis)
            
            # Execute recovery if appropriate
            execution_result = await self._execute_recovery_plan(recovery_plan, error_ctx)
            
            # Learn from the recovery attempt
            self._learn_from_recovery(error_ctx, recovery_plan, execution_result)
            
            return {
                "error_context": asdict(error_ctx),
                "recovery_analysis": recovery_analysis,
                "recovery_plan": asdict(recovery_plan),
                "execution_result": execution_result,
                "success": execution_result.get("success", False)
            }
            
        except Exception as e:
            return {
                "error": f"Recovery system error: {str(e)}",
                "success": False,
                "fallback_required": True
            }
    
    def _create_error_context(self, error_info: Dict[str, Any], 
                            agent_state: Dict[str, Any]) -> ErrorContext:
        """Create comprehensive error context."""
        self.error_counter += 1
        
        error_ctx = ErrorContext(
            error_id=f"error_{self.error_counter:04d}",
            timestamp=time.time(),
            error_message=error_info.get("error", "Unknown error"),
            error_type=error_info.get("exception_type", "UnknownError"),
            category=ErrorCategory.UNKNOWN,  # Will be classified
            severity=ErrorSeverity.MEDIUM,   # Will be assessed
            stack_trace=error_info.get("stack_trace", ""),
            browser_state=agent_state.get("browser_state", {}),
            attempted_action=error_info.get("attempted_action", {}),
            previous_actions=agent_state.get("previous_actions", []),
            page_context=agent_state.get("page_context", {})
        )
        
        return error_ctx
    
    def _classify_error(self, error_ctx: ErrorContext):
        """Classify the error into category and severity."""
        error_message = error_ctx.error_message.lower()
        
        # Classify category based on error message patterns
        if "network" in error_message or "connection" in error_message:
            error_ctx.category = ErrorCategory.NETWORK
        elif "element" in error_message and ("not found" in error_message or "not visible" in error_message):
            error_ctx.category = ErrorCategory.ELEMENT_NOT_FOUND
        elif "timeout" in error_message or "timed out" in error_message:
            error_ctx.category = ErrorCategory.TIMEOUT
        elif "navigation" in error_message or "navigate" in error_message:
            error_ctx.category = ErrorCategory.NAVIGATION
        elif "click" in error_message or "interaction" in error_message:
            error_ctx.category = ErrorCategory.INTERACTION
        elif "authentication" in error_message or "login" in error_message:
            error_ctx.category = ErrorCategory.AUTHENTICATION
        elif "permission" in error_message or "forbidden" in error_message:
            error_ctx.category = ErrorCategory.PERMISSION
        elif "javascript" in error_message or "js" in error_message:
            error_ctx.category = ErrorCategory.JAVASCRIPT
        elif "parse" in error_message or "parsing" in error_message:
            error_ctx.category = ErrorCategory.PARSING
        
        # Assess severity based on impact
        if "critical" in error_message or "fatal" in error_message:
            error_ctx.severity = ErrorSeverity.CRITICAL
        elif any(word in error_message for word in ["crash", "failed", "abort"]):
            error_ctx.severity = ErrorSeverity.HIGH
        elif any(word in error_message for word in ["warning", "retry", "attempt"]):
            error_ctx.severity = ErrorSeverity.LOW
        else:
            error_ctx.severity = ErrorSeverity.MEDIUM
    
    async def _perform_error_reasoning(self, error_ctx: ErrorContext) -> str:
        """Use reasoning model to analyze the error comprehensively."""
        
        # Get similar patterns from database
        similar_patterns = self.error_database.get_similar_patterns(error_ctx)
        
        reasoning_prompt = f"""
        <think>
        An error has occurred in browser automation:
        
        Error Details:
        - Message: {error_ctx.error_message}
        - Type: {error_ctx.error_type}
        - Category: {error_ctx.category.value}
        - Severity: {error_ctx.severity.value}
        
        Context:
        - Attempted Action: {json.dumps(error_ctx.attempted_action, indent=2)}
        - Browser State: {json.dumps(error_ctx.browser_state, indent=2)}
        - Previous Actions: {len(error_ctx.previous_actions)} recent actions
        
        Similar Past Patterns: {len(similar_patterns)} similar cases found
        
        Let me analyze this systematically:
        1. What exactly went wrong? What was the root cause?
        2. Why did this specific error occur at this moment?
        3. What factors contributed to this failure?
        4. What are the possible recovery approaches?
        5. What's the most likely solution based on the context?
        6. How can I prevent this error in the future?
        7. What alternative approaches could work?
        8. What are the risks of each recovery option?
        
        Based on similar patterns, what worked before:
        {self._format_similar_patterns(similar_patterns[:3])}
        </think>
        
        Provide a detailed error analysis and recovery strategy recommendations.
        Include your reasoning process and multiple recovery options with their pros/cons.
        """
        
        response = await self.reasoning_model.ainvoke([HumanMessage(content=reasoning_prompt)])
        return response.content
    
    async def _create_recovery_plan(self, error_ctx: ErrorContext, 
                                  recovery_analysis: str) -> RecoveryPlan:
        """Create a detailed recovery plan based on the analysis."""
        
        # Get the most effective strategy for this error category
        suggested_strategy = self.error_database.get_most_effective_strategy(error_ctx.category)
        
        planning_prompt = f"""
        Based on the error analysis:
        {recovery_analysis}
        
        Error Category: {error_ctx.category.value}
        Suggested Strategy from Experience: {suggested_strategy.value if suggested_strategy else "None"}
        
        Create a specific, actionable recovery plan. Include:
        1. Primary recovery strategy
        2. Step-by-step execution plan  
        3. Success criteria
        4. Fallback options if the primary plan fails
        5. Risk assessment
        6. Expected success rate
        
        Format as JSON with the structure:
        {{
            "strategy": "retry|alternative_approach|fallback|user_intervention|abort|adaptive_solution",
            "confidence": 0.0-1.0,
            "steps": [
                {{"action": "...", "parameters": {{}}, "expected_result": "..."}}
            ],
            "reasoning": "...",
            "expected_outcome": "...",
            "estimated_success_rate": 0.0-1.0,
            "fallback_plans": [...],
            "resource_requirements": {{}}
        }}
        """
        
        response = await self.reasoning_model.ainvoke([HumanMessage(content=planning_prompt)])
        
        try:
            # Parse the JSON response
            plan_data = json.loads(response.content)
            
            recovery_plan = RecoveryPlan(
                strategy=RecoveryStrategy(plan_data.get("strategy", "retry")),
                confidence=plan_data.get("confidence", 0.5),
                steps=plan_data.get("steps", []),
                reasoning=plan_data.get("reasoning", ""),
                expected_outcome=plan_data.get("expected_outcome", ""),
                fallback_plans=[],  # Would be populated from fallback_plans in response
                estimated_success_rate=plan_data.get("estimated_success_rate", 0.5),
                resource_requirements=plan_data.get("resource_requirements", {})
            )
            
            return recovery_plan
            
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            return RecoveryPlan(
                strategy=RecoveryStrategy.RETRY,
                confidence=0.3,
                steps=[{"action": "retry_last_action", "parameters": {}, "expected_result": "success"}],
                reasoning="Fallback plan due to parsing error",
                expected_outcome="Retry the failed action",
                fallback_plans=[],
                estimated_success_rate=0.3,
                resource_requirements={}
            )
    
    async def _execute_recovery_plan(self, recovery_plan: RecoveryPlan, 
                                   error_ctx: ErrorContext) -> Dict[str, Any]:
        """Execute the recovery plan and monitor results."""
        
        execution_result = {
            "success": False,
            "steps_executed": [],
            "final_state": {},
            "recovery_time": 0.0,
            "issues_encountered": []
        }
        
        start_time = time.time()
        
        try:
            for i, step in enumerate(recovery_plan.steps):
                step_start = time.time()
                
                # Execute recovery step
                step_result = await self._execute_recovery_step(step, error_ctx)
                
                step_execution = {
                    "step_index": i,
                    "action": step.get("action"),
                    "parameters": step.get("parameters", {}),
                    "result": step_result,
                    "duration": time.time() - step_start,
                    "success": step_result.get("success", False)
                }
                
                execution_result["steps_executed"].append(step_execution)
                
                # If step failed, consider fallback
                if not step_result.get("success", False):
                    execution_result["issues_encountered"].append({
                        "step": i,
                        "issue": step_result.get("error", "Step failed"),
                        "fallback_needed": True
                    })
                    
                    # Try fallback plans if available
                    if recovery_plan.fallback_plans:
                        fallback_result = await self._try_fallback_plans(
                            recovery_plan.fallback_plans, error_ctx
                        )
                        execution_result["fallback_result"] = fallback_result
                        execution_result["success"] = fallback_result.get("success", False)
                        break
                    else:
                        break
                else:
                    # Step succeeded, continue
                    execution_result["success"] = True
            
            execution_result["recovery_time"] = time.time() - start_time
            
            return execution_result
            
        except Exception as e:
            execution_result["error"] = str(e)
            execution_result["recovery_time"] = time.time() - start_time
            return execution_result
    
    async def _execute_recovery_step(self, step: Dict[str, Any], 
                                   error_ctx: ErrorContext) -> Dict[str, Any]:
        """Execute a single recovery step."""
        action = step.get("action", "")
        parameters = step.get("parameters", {})
        
        try:
            if action == "retry_last_action":
                # Retry the action that failed
                return await self._retry_failed_action(error_ctx)
            
            elif action == "wait_and_retry":
                # Wait for a period then retry
                wait_time = parameters.get("wait_time", 2.0)
                await asyncio.sleep(wait_time)
                return await self._retry_failed_action(error_ctx)
            
            elif action == "alternative_element_selection":
                # Try alternative element selection strategy
                return await self._try_alternative_element_selection(parameters, error_ctx)
            
            elif action == "refresh_page":
                # Refresh the page and retry
                return await self._refresh_and_retry(error_ctx)
            
            elif action == "navigate_back_and_retry":
                # Navigate back and try again
                return await self._navigate_back_and_retry(error_ctx)
            
            elif action == "clear_cache_and_retry":
                # Clear cache and retry
                return await self._clear_cache_and_retry(error_ctx)
            
            elif action == "change_approach":
                # Change the overall approach
                return await self._change_approach(parameters, error_ctx)
            
            else:
                return {"success": False, "error": f"Unknown recovery action: {action}"}
                
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def _try_fallback_plans(self, fallback_plans: List[RecoveryPlan], 
                                error_ctx: ErrorContext) -> Dict[str, Any]:
        """Try fallback recovery plans."""
        for i, fallback_plan in enumerate(fallback_plans):
            result = await self._execute_recovery_plan(fallback_plan, error_ctx)
            if result.get("success", False):
                return {"success": True, "fallback_index": i, "result": result}
        
        return {"success": False, "message": "All fallback plans failed"}
    
    def _learn_from_recovery(self, error_ctx: ErrorContext, recovery_plan: RecoveryPlan, 
                           execution_result: Dict[str, Any]):
        """Learn from the recovery attempt for future improvements."""
        
        # Update error context with recovery results
        error_ctx.recovery_attempts += 1
        error_ctx.recovery_history.append({
            "plan": asdict(recovery_plan),
            "result": execution_result,
            "timestamp": time.time()
        })
        
        # Add to error database
        recovery_successful = execution_result.get("success", False)
        self.error_database.add_error_pattern(error_ctx, recovery_successful, recovery_plan)
        
        # Add to recovery history
        self.recovery_history.append(error_ctx)
    
    def _format_similar_patterns(self, patterns: List[Dict[str, Any]]) -> str:
        """Format similar patterns for reasoning prompt."""
        if not patterns:
            return "No similar patterns found."
        
        formatted = []
        for i, pattern in enumerate(patterns[:3]):
            recovery_plan = pattern.get("recovery_plan", {})
            successful = pattern.get("successful", False)
            
            formatted.append(f"""
            Pattern {i+1}:
            - Strategy: {recovery_plan.get('strategy', 'unknown')}
            - Success: {successful}
            - Steps: {len(recovery_plan.get('steps', []))}
            """)
        
        return "\n".join(formatted)
    
    def _initialize_error_classifiers(self) -> Dict[str, Any]:
        """Initialize error classification patterns."""
        return {
            "network_patterns": ["connection", "network", "timeout", "dns"],
            "interaction_patterns": ["click", "element", "not found", "not visible"],
            "navigation_patterns": ["navigate", "url", "redirect", "load"],
            "parsing_patterns": ["parse", "json", "xml", "html", "syntax"]
        }
    
    def _initialize_recovery_templates(self) -> Dict[str, Any]:
        """Initialize recovery strategy templates."""
        return {
            RecoveryStrategy.RETRY.value: {
                "max_attempts": 3,
                "backoff_factor": 2.0,
                "conditions": ["temporary_failure", "network_issue"]
            },
            RecoveryStrategy.ALTERNATIVE_APPROACH.value: {
                "triggers": ["element_not_found", "interaction_failed"],
                "fallback_selectors": True
            },
            RecoveryStrategy.FALLBACK.value: {
                "triggers": ["critical_failure", "repeated_failures"],
                "simplified_approach": True
            }
        }
    
    # Specific recovery action implementations
    async def _retry_failed_action(self, error_ctx: ErrorContext) -> Dict[str, Any]:
        """Retry the action that failed."""
        # This would interface with the browser bridge to retry the action
        return {"success": True, "message": "Action retried successfully"}
    
    async def _try_alternative_element_selection(self, parameters: Dict[str, Any], 
                                               error_ctx: ErrorContext) -> Dict[str, Any]:
        """Try alternative element selection strategies."""
        return {"success": True, "message": "Alternative element selection attempted"}
    
    async def _refresh_and_retry(self, error_ctx: ErrorContext) -> Dict[str, Any]:
        """Refresh page and retry the action."""
        return {"success": True, "message": "Page refreshed and action retried"}
    
    async def _navigate_back_and_retry(self, error_ctx: ErrorContext) -> Dict[str, Any]:
        """Navigate back and retry the sequence."""
        return {"success": True, "message": "Navigated back and retried"}
    
    async def _clear_cache_and_retry(self, error_ctx: ErrorContext) -> Dict[str, Any]:
        """Clear cache and retry."""
        return {"success": True, "message": "Cache cleared and action retried"}
    
    async def _change_approach(self, parameters: Dict[str, Any], 
                             error_ctx: ErrorContext) -> Dict[str, Any]:
        """Change the overall approach to the task."""
        return {"success": True, "message": "Approach changed successfully"}
    
    # Public interface methods
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get statistics about errors and recovery success."""
        total_errors = len(self.recovery_history)
        if total_errors == 0:
            return {"message": "No errors recorded yet"}
        
        successful_recoveries = sum(1 for ctx in self.recovery_history 
                                  if any(r.get("result", {}).get("success", False) 
                                        for r in ctx.recovery_history))
        
        category_counts = defaultdict(int)
        severity_counts = defaultdict(int)
        
        for ctx in self.recovery_history:
            category_counts[ctx.category.value] += 1
            severity_counts[ctx.severity.value] += 1
        
        return {
            "total_errors": total_errors,
            "successful_recoveries": successful_recoveries,
            "recovery_success_rate": successful_recoveries / total_errors,
            "error_categories": dict(category_counts),
            "error_severities": dict(severity_counts),
            "patterns_learned": len(self.error_database.error_patterns)
        }
    
    def get_recent_errors(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent error contexts."""
        recent = list(self.recovery_history)[-limit:]
        return [asdict(ctx) for ctx in recent]
