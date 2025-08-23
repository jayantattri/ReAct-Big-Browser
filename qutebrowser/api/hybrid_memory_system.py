# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Advanced memory and learning system for hybrid autonomous browser.

This module implements sophisticated memory management that combines reasoning traces
with ReAct execution history, enabling continuous learning and adaptation.
"""

import time
import json
import pickle
import sqlite3
import hashlib
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
from pathlib import Path
from enum import Enum

from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import BaseMessage, HumanMessage, AIMessage


class MemoryType(Enum):
    """Types of memory stored in the system."""
    REASONING_TRACE = "reasoning_trace"
    EXECUTION_STEP = "execution_step"
    TASK_OUTCOME = "task_outcome"
    ERROR_PATTERN = "error_pattern"
    SUCCESS_PATTERN = "success_pattern"
    USER_PREFERENCE = "user_preference"
    WORKFLOW_PATTERN = "workflow_pattern"
    PERFORMANCE_DATA = "performance_data"


class LearningSignal(Enum):
    """Signals for learning importance."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    CRITICAL = "critical"


@dataclass
class MemoryRecord:
    """A single memory record with metadata."""
    memory_id: str
    memory_type: MemoryType
    content: Dict[str, Any]
    timestamp: float
    importance_score: float
    learning_signal: LearningSignal
    tags: List[str]
    context_hash: str
    access_count: int = 0
    last_accessed: float = 0.0
    
    def update_access(self):
        """Update access statistics."""
        self.access_count += 1
        self.last_accessed = time.time()


@dataclass
class WorkflowPattern:
    """A learned workflow pattern."""
    pattern_id: str
    pattern_name: str
    trigger_conditions: Dict[str, Any]
    action_sequence: List[Dict[str, Any]]
    success_rate: float
    usage_count: int
    effectiveness_score: float
    context_requirements: Dict[str, Any]
    learned_from_tasks: List[str]
    
    def calculate_match_score(self, current_context: Dict[str, Any]) -> float:
        """Calculate how well this pattern matches the current context."""
        # Simple implementation - could be enhanced with ML
        matches = 0
        total = len(self.trigger_conditions)
        
        for key, expected_value in self.trigger_conditions.items():
            if key in current_context and current_context[key] == expected_value:
                matches += 1
        
        return matches / total if total > 0 else 0.0


class WorkflowPatternDatabase:
    """Database for storing and retrieving workflow patterns."""
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or Path("hybrid_browser_patterns.db")
        self.patterns: Dict[str, WorkflowPattern] = {}
        self.pattern_index = defaultdict(list)  # Index by tags/categories
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize the SQLite database for persistent storage."""
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS workflow_patterns (
                pattern_id TEXT PRIMARY KEY,
                pattern_name TEXT,
                trigger_conditions TEXT,
                action_sequence TEXT,
                success_rate REAL,
                usage_count INTEGER,
                effectiveness_score REAL,
                context_requirements TEXT,
                learned_from_tasks TEXT,
                created_at REAL,
                updated_at REAL
            )
        """)
        self.conn.commit()
        self._load_patterns_from_db()
    
    def _load_patterns_from_db(self):
        """Load patterns from database into memory."""
        cursor = self.conn.execute("SELECT * FROM workflow_patterns")
        for row in cursor.fetchall():
            pattern = WorkflowPattern(
                pattern_id=row[0],
                pattern_name=row[1],
                trigger_conditions=json.loads(row[2]),
                action_sequence=json.loads(row[3]),
                success_rate=row[4],
                usage_count=row[5],
                effectiveness_score=row[6],
                context_requirements=json.loads(row[7]),
                learned_from_tasks=json.loads(row[8])
            )
            self.patterns[pattern.pattern_id] = pattern
    
    def add_successful_pattern(self, trace: Dict[str, Any]):
        """Add a successful execution pattern."""
        pattern_id = self._generate_pattern_id(trace)
        
        if pattern_id in self.patterns:
            # Update existing pattern
            pattern = self.patterns[pattern_id]
            pattern.usage_count += 1
            pattern.success_rate = (pattern.success_rate * (pattern.usage_count - 1) + 1.0) / pattern.usage_count
            pattern.effectiveness_score = min(pattern.effectiveness_score + 0.1, 1.0)
        else:
            # Create new pattern
            pattern = self._extract_pattern_from_trace(trace)
            self.patterns[pattern_id] = pattern
        
        self._save_pattern_to_db(self.patterns[pattern_id])
    
    def add_failed_pattern(self, trace: Dict[str, Any]):
        """Add a failed execution pattern for learning."""
        pattern_id = self._generate_pattern_id(trace)
        
        if pattern_id in self.patterns:
            pattern = self.patterns[pattern_id]
            pattern.usage_count += 1
            pattern.success_rate = (pattern.success_rate * (pattern.usage_count - 1) + 0.0) / pattern.usage_count
            pattern.effectiveness_score = max(pattern.effectiveness_score - 0.2, 0.0)
            self._save_pattern_to_db(pattern)
    
    def find_similar_tasks(self, current_task: str) -> Dict[str, Any]:
        """Find patterns from similar tasks."""
        similar_patterns = []
        
        for pattern in self.patterns.values():
            # Simple similarity based on keywords - could be enhanced with embeddings
            task_words = set(current_task.lower().split())
            pattern_words = set(pattern.pattern_name.lower().split())
            
            similarity = len(task_words & pattern_words) / len(task_words | pattern_words)
            if similarity > 0.3:  # Threshold for similarity
                similar_patterns.append({
                    "pattern": pattern,
                    "similarity": similarity
                })
        
        # Sort by similarity and effectiveness
        similar_patterns.sort(key=lambda x: (x["similarity"], x["pattern"].effectiveness_score), reverse=True)
        
        return {
            "similar_patterns": similar_patterns[:5],  # Top 5
            "total_found": len(similar_patterns)
        }
    
    def get_best_pattern_for_context(self, context: Dict[str, Any]) -> Optional[WorkflowPattern]:
        """Get the best pattern matching the current context."""
        best_pattern = None
        best_score = 0.0
        
        for pattern in self.patterns.values():
            match_score = pattern.calculate_match_score(context)
            combined_score = match_score * pattern.effectiveness_score
            
            if combined_score > best_score:
                best_score = combined_score
                best_pattern = pattern
        
        return best_pattern if best_score > 0.5 else None
    
    def _generate_pattern_id(self, trace: Dict[str, Any]) -> str:
        """Generate a unique pattern ID based on trace characteristics."""
        # Create hash based on task type and action sequence
        task_type = trace.get("task", "unknown")
        execution_steps = trace.get("execution_steps", [])
        
        # Extract action types from steps
        actions = [step.get("action", "") for step in execution_steps if isinstance(step, dict)]
        action_signature = "-".join(actions[:5])  # First 5 actions
        
        pattern_string = f"{task_type}:{action_signature}"
        return hashlib.md5(pattern_string.encode()).hexdigest()[:16]
    
    def _extract_pattern_from_trace(self, trace: Dict[str, Any]) -> WorkflowPattern:
        """Extract a workflow pattern from an execution trace."""
        task = trace.get("task", "unknown")
        execution_steps = trace.get("execution_steps", [])
        
        # Extract trigger conditions
        trigger_conditions = {
            "task_type": self._classify_task_type(task),
            "step_count_range": self._get_step_count_range(len(execution_steps))
        }
        
        # Extract action sequence
        action_sequence = []
        for step in execution_steps:
            if isinstance(step, dict):
                action_sequence.append({
                    "action": step.get("action", ""),
                    "tool": step.get("tool", ""),
                    "expected_result": step.get("result", {}).get("success", False)
                })
        
        pattern_id = self._generate_pattern_id(trace)
        
        return WorkflowPattern(
            pattern_id=pattern_id,
            pattern_name=f"Pattern for {task[:50]}...",
            trigger_conditions=trigger_conditions,
            action_sequence=action_sequence,
            success_rate=1.0,  # Initial success
            usage_count=1,
            effectiveness_score=0.8,  # Initial score
            context_requirements={},
            learned_from_tasks=[task]
        )
    
    def _classify_task_type(self, task: str) -> str:
        """Classify the type of task."""
        task_lower = task.lower()
        
        if any(word in task_lower for word in ["research", "find", "search"]):
            return "research"
        elif any(word in task_lower for word in ["form", "fill", "submit"]):
            return "form_interaction"
        elif any(word in task_lower for word in ["login", "authenticate", "signin"]):
            return "authentication"
        elif any(word in task_lower for word in ["download", "save", "export"]):
            return "download"
        elif any(word in task_lower for word in ["navigate", "go to", "visit"]):
            return "navigation"
        else:
            return "general"
    
    def _get_step_count_range(self, step_count: int) -> str:
        """Get a range category for step count."""
        if step_count <= 3:
            return "simple"
        elif step_count <= 10:
            return "moderate"
        elif step_count <= 20:
            return "complex"
        else:
            return "very_complex"
    
    def _save_pattern_to_db(self, pattern: WorkflowPattern):
        """Save pattern to database."""
        self.conn.execute("""
            INSERT OR REPLACE INTO workflow_patterns 
            (pattern_id, pattern_name, trigger_conditions, action_sequence, 
             success_rate, usage_count, effectiveness_score, context_requirements, 
             learned_from_tasks, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pattern.pattern_id,
            pattern.pattern_name,
            json.dumps(pattern.trigger_conditions),
            json.dumps(pattern.action_sequence),
            pattern.success_rate,
            pattern.usage_count,
            pattern.effectiveness_score,
            json.dumps(pattern.context_requirements),
            json.dumps(pattern.learned_from_tasks),
            time.time(),
            time.time()
        ))
        self.conn.commit()


class HybridReActMemory:
    """Advanced memory system combining reasoning traces with ReAct history."""
    
    def __init__(self, memory_limit: int = 10000, db_path: Optional[Path] = None):
        """Initialize the hybrid memory system.
        
        Args:
            memory_limit: Maximum number of memory records to keep in working memory
            db_path: Path to the database file for persistent storage
        """
        self.memory_limit = memory_limit
        self.db_path = db_path or Path("hybrid_browser_memory.db")
        
        # Working memory (fast access)
        self.working_memory: Dict[str, MemoryRecord] = {}
        self.memory_index = defaultdict(list)  # Index by type, tags, etc.
        
        # Conversation memory for LangChain integration
        self.conversation_memory = ConversationBufferWindowMemory(
            k=30,  # Keep last 30 exchanges
            memory_key="chat_history",
            return_messages=True
        )
        
        # Specialized memories
        self.reasoning_traces: deque[Dict[str, Any]] = deque(maxlen=1000)
        self.successful_strategies: deque[Dict[str, Any]] = deque(maxlen=500)
        self.failed_strategies: deque[Dict[str, Any]] = deque(maxlen=500)
        
        # Performance and learning tracking
        self.task_performance: Dict[str, List[float]] = defaultdict(list)
        self.pattern_effectiveness: Dict[str, float] = defaultdict(float)
        
        # Pattern learning database
        self.learned_patterns = WorkflowPatternDatabase(db_path)
        
        # Initialize persistent storage
        self._initialize_database()
        self._load_critical_memories()
    
    def _initialize_database(self):
        """Initialize SQLite database for persistent memory storage."""
        self.conn = sqlite3.connect(str(self.db_path))
        
        # Create memory records table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_records (
                memory_id TEXT PRIMARY KEY,
                memory_type TEXT,
                content TEXT,
                timestamp REAL,
                importance_score REAL,
                learning_signal TEXT,
                tags TEXT,
                context_hash TEXT,
                access_count INTEGER,
                last_accessed REAL
            )
        """)
        
        # Create performance tracking table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                metric_id TEXT PRIMARY KEY,
                task_type TEXT,
                performance_data TEXT,
                timestamp REAL
            )
        """)
        
        self.conn.commit()
    
    def _load_critical_memories(self):
        """Load critical memories from database into working memory."""
        # Load high-importance memories
        cursor = self.conn.execute("""
            SELECT * FROM memory_records 
            WHERE importance_score > 0.8 
            ORDER BY importance_score DESC, last_accessed DESC 
            LIMIT 100
        """)
        
        for row in cursor.fetchall():
            memory_record = MemoryRecord(
                memory_id=row[0],
                memory_type=MemoryType(row[1]),
                content=json.loads(row[2]),
                timestamp=row[3],
                importance_score=row[4],
                learning_signal=LearningSignal(row[5]),
                tags=json.loads(row[6]),
                context_hash=row[7],
                access_count=row[8],
                last_accessed=row[9]
            )
            self.working_memory[memory_record.memory_id] = memory_record
            self._index_memory_record(memory_record)
    
    def add_reasoning_trace(self, task: str, internal_reasoning: str, 
                          execution_result: str, success: bool):
        """Track complete reasoning + execution cycles."""
        
        trace = {
            "task": task,
            "internal_reasoning": internal_reasoning,
            "execution_steps": self._extract_react_steps(execution_result),
            "success": success,
            "performance_metrics": self._calculate_performance(execution_result),
            "timestamp": time.time()
        }
        
        # Add to working memory
        self.reasoning_traces.append(trace)
        
        # Create memory record
        memory_id = f"reasoning_{int(time.time() * 1000)}"
        learning_signal = LearningSignal.POSITIVE if success else LearningSignal.NEGATIVE
        importance_score = self._calculate_importance_score(trace, success)
        
        memory_record = MemoryRecord(
            memory_id=memory_id,
            memory_type=MemoryType.REASONING_TRACE,
            content=trace,
            timestamp=time.time(),
            importance_score=importance_score,
            learning_signal=learning_signal,
            tags=self._extract_tags_from_task(task),
            context_hash=self._calculate_context_hash(trace)
        )
        
        self._store_memory_record(memory_record)
        
        # Learn from patterns
        if success:
            self.learned_patterns.add_successful_pattern(trace)
            self.successful_strategies.append(trace)
        else:
            self.learned_patterns.add_failed_pattern(trace)
            self.failed_strategies.append(trace)
        
        # Update performance tracking
        task_type = self._classify_task_type(task)
        performance_score = 1.0 if success else 0.0
        self.task_performance[task_type].append(performance_score)
    
    def get_relevant_experience(self, current_task: str) -> Dict[str, Any]:
        """Retrieve relevant past experiences for current task."""
        
        # Get similar tasks from pattern database
        similar_patterns = self.learned_patterns.find_similar_tasks(current_task)
        
        # Get relevant memories from working memory
        relevant_memories = self._find_relevant_memories(current_task)
        
        # Get performance insights
        task_type = self._classify_task_type(current_task)
        performance_history = self.task_performance.get(task_type, [])
        
        return {
            "similar_patterns": similar_patterns,
            "relevant_memories": relevant_memories,
            "performance_history": {
                "average_success_rate": sum(performance_history) / len(performance_history) if performance_history else 0.0,
                "total_attempts": len(performance_history),
                "recent_trend": performance_history[-5:] if len(performance_history) >= 5 else performance_history
            },
            "recommended_approach": self._get_recommended_approach(current_task),
            "potential_pitfalls": self._identify_potential_pitfalls(current_task)
        }
    
    def store_execution_step(self, step_data: Dict[str, Any], success: bool, 
                           context: Dict[str, Any]):
        """Store individual execution step for learning."""
        
        memory_id = f"step_{int(time.time() * 1000)}"
        learning_signal = LearningSignal.POSITIVE if success else LearningSignal.NEGATIVE
        
        memory_record = MemoryRecord(
            memory_id=memory_id,
            memory_type=MemoryType.EXECUTION_STEP,
            content={
                "step_data": step_data,
                "context": context,
                "success": success
            },
            timestamp=time.time(),
            importance_score=0.6 if success else 0.4,
            learning_signal=learning_signal,
            tags=self._extract_tags_from_step(step_data),
            context_hash=self._calculate_context_hash(context)
        )
        
        self._store_memory_record(memory_record)
    
    def store_user_preference(self, preference_data: Dict[str, Any]):
        """Store user preferences for personalization."""
        
        memory_id = f"pref_{preference_data.get('type', 'general')}_{int(time.time())}"
        
        memory_record = MemoryRecord(
            memory_id=memory_id,
            memory_type=MemoryType.USER_PREFERENCE,
            content=preference_data,
            timestamp=time.time(),
            importance_score=0.9,  # High importance for personalization
            learning_signal=LearningSignal.POSITIVE,
            tags=["user_preference", preference_data.get("category", "general")],
            context_hash=self._calculate_context_hash(preference_data)
        )
        
        self._store_memory_record(memory_record)
    
    def get_performance_insights(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """Get performance insights and learning recommendations."""
        
        if task_type:
            performance_data = self.task_performance.get(task_type, [])
            task_types = [task_type]
        else:
            performance_data = []
            for data in self.task_performance.values():
                performance_data.extend(data)
            task_types = list(self.task_performance.keys())
        
        if not performance_data:
            return {"message": "No performance data available"}
        
        insights = {
            "overall_success_rate": sum(performance_data) / len(performance_data),
            "total_tasks": len(performance_data),
            "task_types_analyzed": task_types,
            "performance_trend": self._calculate_performance_trend(performance_data),
            "improvement_areas": self._identify_improvement_areas(),
            "successful_patterns": len(self.successful_strategies),
            "learned_patterns": len(self.learned_patterns.patterns)
        }
        
        return insights
    
    def optimize_memory_usage(self):
        """Optimize memory usage by archiving old memories."""
        
        # Sort working memory by importance and access patterns
        memory_items = list(self.working_memory.items())
        memory_items.sort(key=lambda x: (x[1].importance_score, x[1].last_accessed), reverse=True)
        
        # Keep only the most important/recent memories in working memory
        if len(memory_items) > self.memory_limit:
            to_archive = memory_items[self.memory_limit:]
            
            for memory_id, memory_record in to_archive:
                # Save to database if not already there
                self._save_memory_to_db(memory_record)
                
                # Remove from working memory
                del self.working_memory[memory_id]
                self._remove_from_index(memory_record)
    
    def _extract_react_steps(self, execution_result: str) -> List[Dict[str, Any]]:
        """Extract ReAct steps from execution result."""
        # Parse execution result to extract individual steps
        # This would be implemented based on the actual format of execution_result
        return []
    
    def _calculate_performance(self, execution_result: str) -> Dict[str, Any]:
        """Calculate performance metrics from execution."""
        return {
            "execution_time": 0.0,
            "success_rate": 1.0,
            "efficiency_score": 0.8
        }
    
    def _calculate_importance_score(self, trace: Dict[str, Any], success: bool) -> float:
        """Calculate importance score for a trace."""
        base_score = 0.7 if success else 0.3
        
        # Increase importance for complex tasks
        execution_steps = trace.get("execution_steps", [])
        complexity_bonus = min(len(execution_steps) * 0.05, 0.3)
        
        # Increase importance for novel patterns
        novelty_bonus = 0.1 if self._is_novel_pattern(trace) else 0.0
        
        return min(base_score + complexity_bonus + novelty_bonus, 1.0)
    
    def _extract_tags_from_task(self, task: str) -> List[str]:
        """Extract tags from task description."""
        tags = []
        
        # Add task type tags
        task_type = self._classify_task_type(task)
        tags.append(task_type)
        
        # Add domain-specific tags
        task_lower = task.lower()
        if "form" in task_lower:
            tags.append("form_interaction")
        if "login" in task_lower:
            tags.append("authentication")
        if "search" in task_lower:
            tags.append("search")
        if "download" in task_lower:
            tags.append("download")
        
        return tags
    
    def _extract_tags_from_step(self, step_data: Dict[str, Any]) -> List[str]:
        """Extract tags from execution step."""
        tags = []
        
        action = step_data.get("action", "")
        if action:
            tags.append(f"action_{action}")
        
        tool = step_data.get("tool", "")
        if tool:
            tags.append(f"tool_{tool}")
        
        return tags
    
    def _calculate_context_hash(self, data: Dict[str, Any]) -> str:
        """Calculate hash for context similarity."""
        # Create a stable hash based on key context elements
        context_string = json.dumps(data, sort_keys=True)
        return hashlib.md5(context_string.encode()).hexdigest()[:16]
    
    def _store_memory_record(self, memory_record: MemoryRecord):
        """Store memory record in working memory and index it."""
        self.working_memory[memory_record.memory_id] = memory_record
        self._index_memory_record(memory_record)
        
        # Save to database for persistence
        self._save_memory_to_db(memory_record)
        
        # Optimize memory if needed
        if len(self.working_memory) > self.memory_limit * 1.1:  # 10% buffer
            self.optimize_memory_usage()
    
    def _index_memory_record(self, memory_record: MemoryRecord):
        """Add memory record to indices for fast retrieval."""
        # Index by type
        self.memory_index[f"type_{memory_record.memory_type.value}"].append(memory_record.memory_id)
        
        # Index by tags
        for tag in memory_record.tags:
            self.memory_index[f"tag_{tag}"].append(memory_record.memory_id)
        
        # Index by learning signal
        self.memory_index[f"signal_{memory_record.learning_signal.value}"].append(memory_record.memory_id)
    
    def _remove_from_index(self, memory_record: MemoryRecord):
        """Remove memory record from indices."""
        # Remove from type index
        type_key = f"type_{memory_record.memory_type.value}"
        if memory_record.memory_id in self.memory_index[type_key]:
            self.memory_index[type_key].remove(memory_record.memory_id)
        
        # Remove from tag indices
        for tag in memory_record.tags:
            tag_key = f"tag_{tag}"
            if memory_record.memory_id in self.memory_index[tag_key]:
                self.memory_index[tag_key].remove(memory_record.memory_id)
        
        # Remove from signal index
        signal_key = f"signal_{memory_record.learning_signal.value}"
        if memory_record.memory_id in self.memory_index[signal_key]:
            self.memory_index[signal_key].remove(memory_record.memory_id)
    
    def _save_memory_to_db(self, memory_record: MemoryRecord):
        """Save memory record to database."""
        self.conn.execute("""
            INSERT OR REPLACE INTO memory_records 
            (memory_id, memory_type, content, timestamp, importance_score, 
             learning_signal, tags, context_hash, access_count, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            memory_record.memory_id,
            memory_record.memory_type.value,
            json.dumps(memory_record.content),
            memory_record.timestamp,
            memory_record.importance_score,
            memory_record.learning_signal.value,
            json.dumps(memory_record.tags),
            memory_record.context_hash,
            memory_record.access_count,
            memory_record.last_accessed
        ))
        self.conn.commit()
    
    def _find_relevant_memories(self, current_task: str) -> List[Dict[str, Any]]:
        """Find relevant memories for the current task."""
        task_tags = self._extract_tags_from_task(current_task)
        relevant_memories = []
        
        # Find memories with matching tags
        for tag in task_tags:
            tag_key = f"tag_{tag}"
            memory_ids = self.memory_index.get(tag_key, [])
            
            for memory_id in memory_ids:
                if memory_id in self.working_memory:
                    memory = self.working_memory[memory_id]
                    memory.update_access()
                    relevant_memories.append({
                        "memory": asdict(memory),
                        "relevance_score": self._calculate_relevance_score(memory, current_task)
                    })
        
        # Sort by relevance and importance
        relevant_memories.sort(
            key=lambda x: (x["relevance_score"], x["memory"]["importance_score"]), 
            reverse=True
        )
        
        return relevant_memories[:10]  # Top 10 most relevant
    
    def _calculate_relevance_score(self, memory: MemoryRecord, current_task: str) -> float:
        """Calculate relevance score between memory and current task."""
        # Simple implementation - could be enhanced with embeddings
        current_task_words = set(current_task.lower().split())
        
        # Check content for word overlap
        content_text = json.dumps(memory.content).lower()
        content_words = set(content_text.split())
        
        word_overlap = len(current_task_words & content_words) / len(current_task_words | content_words)
        
        # Boost score for recent and high-importance memories
        recency_bonus = max(0, 1 - (time.time() - memory.timestamp) / (24 * 3600))  # Decay over 24 hours
        importance_bonus = memory.importance_score
        
        return word_overlap * 0.6 + recency_bonus * 0.2 + importance_bonus * 0.2
    
    def _get_recommended_approach(self, current_task: str) -> Dict[str, Any]:
        """Get recommended approach based on learned patterns."""
        # Get context for current task
        context = {
            "task_type": self._classify_task_type(current_task)
        }
        
        # Find best matching pattern
        best_pattern = self.learned_patterns.get_best_pattern_for_context(context)
        
        if best_pattern:
            return {
                "has_recommendation": True,
                "pattern_id": best_pattern.pattern_id,
                "success_rate": best_pattern.success_rate,
                "action_sequence": best_pattern.action_sequence[:3],  # First 3 actions
                "confidence": best_pattern.effectiveness_score
            }
        else:
            return {
                "has_recommendation": False,
                "message": "No similar patterns found, using general approach"
            }
    
    def _identify_potential_pitfalls(self, current_task: str) -> List[str]:
        """Identify potential pitfalls based on failed experiences."""
        pitfalls = []
        
        task_type = self._classify_task_type(current_task)
        
        # Analyze failed strategies for this task type
        for failed_trace in self.failed_strategies:
            failed_task_type = self._classify_task_type(failed_trace.get("task", ""))
            if failed_task_type == task_type:
                # Extract common failure patterns
                execution_steps = failed_trace.get("execution_steps", [])
                if execution_steps:
                    pitfalls.append(f"Avoid pattern: {execution_steps[0].get('action', 'unknown')}")
        
        # Remove duplicates and limit
        return list(set(pitfalls))[:5]
    
    def _classify_task_type(self, task: str) -> str:
        """Classify the type of task (same as in pattern database)."""
        task_lower = task.lower()
        
        if any(word in task_lower for word in ["research", "find", "search"]):
            return "research"
        elif any(word in task_lower for word in ["form", "fill", "submit"]):
            return "form_interaction"
        elif any(word in task_lower for word in ["login", "authenticate", "signin"]):
            return "authentication"
        elif any(word in task_lower for word in ["download", "save", "export"]):
            return "download"
        elif any(word in task_lower for word in ["navigate", "go to", "visit"]):
            return "navigation"
        else:
            return "general"
    
    def _is_novel_pattern(self, trace: Dict[str, Any]) -> bool:
        """Check if this is a novel pattern."""
        # Simple implementation - check if we have similar patterns
        task_type = self._classify_task_type(trace.get("task", ""))
        
        for pattern in self.learned_patterns.patterns.values():
            if pattern.trigger_conditions.get("task_type") == task_type:
                return False
        
        return True
    
    def _calculate_performance_trend(self, performance_data: List[float]) -> str:
        """Calculate performance trend."""
        if len(performance_data) < 5:
            return "insufficient_data"
        
        recent = performance_data[-5:]
        older = performance_data[-10:-5] if len(performance_data) >= 10 else performance_data[:-5]
        
        if not older:
            return "insufficient_historical_data"
        
        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        
        if recent_avg > older_avg + 0.1:
            return "improving"
        elif recent_avg < older_avg - 0.1:
            return "declining"
        else:
            return "stable"
    
    def _identify_improvement_areas(self) -> List[str]:
        """Identify areas that need improvement."""
        improvement_areas = []
        
        for task_type, performance_data in self.task_performance.items():
            if performance_data:
                avg_performance = sum(performance_data) / len(performance_data)
                if avg_performance < 0.7:  # Below 70% success rate
                    improvement_areas.append(task_type)
        
        return improvement_areas
    
    def close(self):
        """Close database connections."""
        if hasattr(self, 'conn'):
            self.conn.close()
        self.learned_patterns.conn.close()
