# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Configuration system for the hybrid autonomous browser.

This module provides comprehensive configuration management for modern reasoning models,
execution modes, performance optimization, and system behavior.
"""

import os
import json
import logging
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict, field
from pathlib import Path
from enum import Enum


class ModelProvider(Enum):
    """Supported reasoning model providers."""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    DEEPSEEK = "deepseek"
    GOOGLE = "google"
    OLLAMA = "ollama"
    LOCAL = "local"


class ExecutionMode(Enum):
    """Execution modes for the hybrid browser."""
    AUTONOMOUS = "autonomous"
    GUIDED = "guided"
    INTERACTIVE = "interactive"
    DEBUG = "debug"
    SIMULATION = "simulation"


class LogLevel(Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


@dataclass
class ModelConfig:
    """Configuration for reasoning models."""
    provider: ModelProvider
    model_name: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 8000
    timeout: int = 30
    retry_attempts: int = 3
    fallback_models: List[str] = field(default_factory=list)
    
    # Model-specific settings
    reasoning_enabled: bool = True
    chain_of_thought_depth: str = "deep"  # shallow, medium, deep
    context_window: int = 128000
    supports_vision: bool = False
    supports_tools: bool = True
    
    # Cost and rate limiting
    cost_per_token: float = 0.0
    rate_limit_rpm: int = 1000
    rate_limit_tpm: int = 80000
    
    # Ollama-specific settings
    ollama_host: str = "http://localhost:11434"
    ollama_model_path: Optional[str] = None
    ollama_num_predict: int = -1  # -1 for unlimited
    ollama_num_ctx: int = 2048
    ollama_temperature: Optional[float] = None  # Uses temperature if None
    ollama_top_k: int = 40
    ollama_top_p: float = 0.9
    ollama_repeat_penalty: float = 1.1
    ollama_seed: Optional[int] = None
    ollama_stop: List[str] = field(default_factory=list)
    
    # Local model optimization
    local_optimization: bool = True
    batch_processing: bool = False  # Local models typically better with single requests
    streaming: bool = True
    keep_alive: str = "5m"  # How long to keep model loaded in Ollama


@dataclass
class ReActConfig:
    """Configuration for ReAct execution patterns."""
    max_iterations: int = 50
    max_reasoning_steps: int = 100
    error_recovery_attempts: int = 5
    adaptation_enabled: bool = True
    learning_enabled: bool = True
    
    # Execution timing
    step_timeout: int = 30
    total_timeout: int = 300
    thinking_time_limit: int = 60
    
    # Quality controls
    confidence_threshold: float = 0.7
    success_verification: bool = True
    intermediate_validation: bool = True
    
    # Memory and context
    context_preservation: bool = True
    step_history_limit: int = 100
    reasoning_trace_limit: int = 50


@dataclass
class PerformanceConfig:
    """Configuration for performance optimization."""
    parallel_analysis: bool = True
    screenshot_optimization: bool = True
    caching_strategy: str = "aggressive"  # none, conservative, aggressive
    memory_management: str = "adaptive"  # fixed, adaptive, unlimited
    
    # Resource limits
    max_memory_mb: int = 2048
    max_cpu_percent: float = 80.0
    max_concurrent_tasks: int = 3
    
    # Optimization settings
    lazy_loading: bool = True
    compression_enabled: bool = True
    batch_processing: bool = True
    
    # Monitoring
    performance_tracking: bool = True
    metrics_collection: bool = True
    profiling_enabled: bool = False


@dataclass
class ToolConfig:
    """Configuration for tool clusters."""
    tool_priorities: Dict[str, str] = field(default_factory=lambda: {
        "browser_planning": "highest",
        "browser_analysis": "high",
        "browser_navigation": "medium",
        "browser_interaction": "medium",
        "browser_automation": "medium"
    })
    
    # Tool behavior
    planning_first: bool = True
    adaptive_tool_selection: bool = True
    tool_failure_recovery: bool = True
    
    # Tool-specific timeouts
    planning_timeout: int = 60
    navigation_timeout: int = 30
    interaction_timeout: int = 15
    analysis_timeout: int = 45
    automation_timeout: int = 120
    
    # Quality settings
    verification_enabled: bool = True
    fallback_strategies: bool = True
    learning_from_failures: bool = True


@dataclass
class SecurityConfig:
    """Security configuration for the hybrid browser."""
    safe_mode: bool = True
    url_whitelist: List[str] = field(default_factory=list)
    url_blacklist: List[str] = field(default_factory=list)
    
    # Action restrictions
    allow_downloads: bool = True
    allow_file_uploads: bool = False
    allow_javascript_execution: bool = True
    allow_form_submissions: bool = True
    
    # Data protection
    data_collection_consent: bool = False
    anonymous_mode: bool = False
    secure_memory_storage: bool = True
    
    # Network security
    ssl_verification: bool = True
    proxy_settings: Optional[Dict[str, str]] = None
    user_agent_randomization: bool = False


@dataclass
class LearningConfig:
    """Configuration for learning and adaptation."""
    pattern_learning: bool = True
    error_learning: bool = True
    performance_learning: bool = True
    user_preference_learning: bool = True
    
    # Learning parameters
    learning_rate: float = 0.1
    memory_retention_days: int = 30
    pattern_confidence_threshold: float = 0.8
    
    # Data persistence
    persistent_storage: bool = True
    database_path: str = "hybrid_browser_data"
    backup_enabled: bool = True
    export_enabled: bool = True
    
    # Privacy
    anonymize_data: bool = True
    data_sharing: bool = False
    retention_policy: str = "auto_cleanup"


@dataclass
class UIConfig:
    """Configuration for user interface and interaction."""
    interactive_mode: bool = True
    progress_display: bool = True
    debug_output: bool = False
    verbose_logging: bool = False
    
    # Visual settings
    screenshot_preview: bool = True
    step_by_step_display: bool = False
    reasoning_display: bool = True
    
    # Interaction settings
    confirmation_prompts: bool = False
    auto_continue: bool = True
    pause_on_errors: bool = False
    
    # Accessibility
    high_contrast: bool = False
    large_text: bool = False
    screen_reader_support: bool = False


@dataclass
class HybridBrowserConfig:
    """Complete configuration for the hybrid autonomous browser."""
    
    # Core configurations
    model: ModelConfig = field(default_factory=lambda: ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        model_name="claude-3-5-sonnet-20241022"
    ))
    
    react: ReActConfig = field(default_factory=ReActConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    tools: ToolConfig = field(default_factory=ToolConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    
    # Global settings
    execution_mode: ExecutionMode = ExecutionMode.AUTONOMOUS
    log_level: LogLevel = LogLevel.INFO
    debug_mode: bool = False
    
    # System settings
    config_version: str = "1.0.0"
    user_id: Optional[str] = None
    workspace_path: Optional[str] = None
    
    def validate(self) -> List[str]:
        """Validate configuration and return any issues."""
        issues = []
        
        # Validate model configuration
        if not self.model.model_name:
            issues.append("Model name is required")
        
        if self.model.provider == ModelProvider.ANTHROPIC and not self.model.api_key:
            if not os.getenv("ANTHROPIC_API_KEY"):
                issues.append("Anthropic API key is required")
        
        if self.model.provider == ModelProvider.OPENAI and not self.model.api_key:
            if not os.getenv("OPENAI_API_KEY"):
                issues.append("OpenAI API key is required")
        
        # Validate performance settings
        if self.performance.max_memory_mb < 512:
            issues.append("Minimum memory requirement is 512MB")
        
        if self.performance.max_concurrent_tasks < 1:
            issues.append("At least 1 concurrent task must be allowed")
        
        # Validate ReAct settings
        if self.react.max_iterations < 5:
            issues.append("Minimum 5 iterations required for ReAct")
        
        if self.react.confidence_threshold < 0.0 or self.react.confidence_threshold > 1.0:
            issues.append("Confidence threshold must be between 0.0 and 1.0")
        
        # Validate security settings
        if self.security.safe_mode and not self.security.ssl_verification:
            issues.append("SSL verification should be enabled in safe mode")
        
        return issues
    
    def optimize_for_performance(self):
        """Optimize configuration for performance."""
        self.performance.parallel_analysis = True
        self.performance.caching_strategy = "aggressive"
        self.performance.lazy_loading = True
        self.performance.compression_enabled = True
        self.performance.batch_processing = True
        
        self.react.adaptation_enabled = True
        self.react.intermediate_validation = False  # Skip for speed
        
        self.ui.progress_display = False  # Reduce UI overhead
        self.ui.screenshot_preview = False
    
    def optimize_for_accuracy(self):
        """Optimize configuration for accuracy over speed."""
        self.react.confidence_threshold = 0.9
        self.react.success_verification = True
        self.react.intermediate_validation = True
        self.react.error_recovery_attempts = 7
        
        self.tools.verification_enabled = True
        self.tools.fallback_strategies = True
        
        self.learning.pattern_confidence_threshold = 0.9
        self.learning.error_learning = True
    
    def optimize_for_safety(self):
        """Optimize configuration for maximum safety."""
        self.security.safe_mode = True
        self.security.allow_downloads = False
        self.security.allow_file_uploads = False
        self.security.ssl_verification = True
        
        self.ui.confirmation_prompts = True
        self.ui.pause_on_errors = True
        self.ui.auto_continue = False
        
        self.react.error_recovery_attempts = 3
        self.learning.data_sharing = False
        self.learning.anonymize_data = True
    
    def optimize_for_local_models(self):
        """Optimize configuration specifically for local models."""
        # Model settings for local optimization
        self.model.local_optimization = True
        self.model.streaming = True
        self.model.timeout = 60  # Local models may be slower
        self.model.batch_processing = False  # Better with individual requests
        
        # Performance settings for local models
        self.performance.parallel_analysis = False  # Sequential processing is often better
        self.performance.caching_strategy = "aggressive"  # Cache more to reduce model calls
        self.performance.memory_management = "adaptive"
        self.performance.max_concurrent_tasks = 1  # One task at a time for stability
        
        # ReAct settings optimized for local models
        self.react.max_iterations = 30  # Fewer iterations to reduce total time
        self.react.thinking_time_limit = 45  # More time for individual thoughts
        self.react.step_timeout = 45  # More time per step
        self.react.total_timeout = 600  # 10 minutes total (local models are slower)
        self.react.confidence_threshold = 0.6  # Slightly lower threshold
        self.react.intermediate_validation = False  # Skip validation for speed
        
        # Tool settings for local models
        self.tools.planning_timeout = 90  # More time for planning
        self.tools.analysis_timeout = 60  # More time for analysis
        self.tools.verification_enabled = False  # Skip verification for speed
        
        # UI settings for local model experience
        self.ui.progress_display = True  # Show progress since it's slower
        self.ui.step_by_step_display = True  # Show what's happening
        self.ui.reasoning_display = True  # Show reasoning process
        
        # Learning settings for local models
        self.learning.pattern_learning = True  # Learn patterns to improve efficiency
        self.learning.learning_rate = 0.15  # Slightly higher learning rate
        self.learning.pattern_confidence_threshold = 0.7  # Lower threshold for patterns


class ConfigManager:
    """Manager for hybrid browser configuration."""
    
    def __init__(self, config_path: Optional[Path] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or Path.home() / ".qutebrowser" / "hybrid_config.json"
        self.config: Optional[HybridBrowserConfig] = None
        self.logger = self._setup_logging()
        
        # Create config directory if it doesn't exist
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
    
    def load_config(self) -> HybridBrowserConfig:
        """Load configuration from file or create default."""
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r') as f:
                    config_data = json.load(f)
                
                # Convert dict to config object
                self.config = self._dict_to_config(config_data)
                self.logger.info(f"Configuration loaded from {self.config_path}")
                
            except Exception as e:
                self.logger.error(f"Error loading config: {e}")
                self.config = HybridBrowserConfig()
                self.logger.info("Using default configuration")
        else:
            self.config = HybridBrowserConfig()
            self.save_config()  # Save default config
            self.logger.info("Created default configuration")
        
        # Validate configuration
        issues = self.config.validate()
        if issues:
            self.logger.warning(f"Configuration issues: {issues}")
        
        return self.config
    
    def save_config(self) -> bool:
        """Save current configuration to file.
        
        Returns:
            True if saved successfully, False otherwise
        """
        if not self.config:
            self.logger.error("No configuration to save")
            return False
        
        try:
            config_dict = asdict(self.config)
            
            # Convert enums to strings for JSON serialization
            config_dict = self._prepare_for_json(config_dict)
            
            with open(self.config_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
            
            self.logger.info(f"Configuration saved to {self.config_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error saving config: {e}")
            return False
    
    def update_config(self, updates: Dict[str, Any]) -> bool:
        """Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
            
        Returns:
            True if updated successfully, False otherwise
        """
        if not self.config:
            self.config = self.load_config()
        
        try:
            # Apply updates using dot notation
            for key, value in updates.items():
                self._set_nested_value(self.config, key, value)
            
            # Validate after updates
            issues = self.config.validate()
            if issues:
                self.logger.warning(f"Configuration issues after update: {issues}")
            
            return self.save_config()
            
        except Exception as e:
            self.logger.error(f"Error updating config: {e}")
            return False
    
    def get_model_config(self, model_name: Optional[str] = None) -> ModelConfig:
        """Get model configuration.
        
        Args:
            model_name: Specific model name to configure for
            
        Returns:
            Model configuration
        """
        if not self.config:
            self.config = self.load_config()
        
        model_config = self.config.model
        
        # Override model name if specified
        if model_name:
            model_config.model_name = model_name
            
            # Set provider based on model name
            if "claude" in model_name.lower():
                model_config.provider = ModelProvider.ANTHROPIC
            elif "gpt" in model_name.lower():
                model_config.provider = ModelProvider.OPENAI
            elif "deepseek" in model_name.lower():
                model_config.provider = ModelProvider.DEEPSEEK
            elif any(ollama_model in model_name.lower() for ollama_model in [
                "llama", "mistral", "codellama", "qwen", "llava", "phi", "gemma", "solar"
            ]):
                model_config.provider = ModelProvider.OLLAMA
                # Apply Ollama optimizations
                model_config.local_optimization = True
                model_config.streaming = True
        
        return model_config
    
    def create_preset_config(self, preset: str) -> HybridBrowserConfig:
        """Create a preset configuration.
        
        Args:
            preset: Preset name (performance, accuracy, safety, debug)
            
        Returns:
            Configured preset
        """
        config = HybridBrowserConfig()
        
        if preset == "performance":
            config.optimize_for_performance()
        elif preset == "accuracy":
            config.optimize_for_accuracy()
        elif preset == "safety":
            config.optimize_for_safety()
        elif preset == "local":
            config.optimize_for_local_models()
        elif preset == "debug":
            config.debug_mode = True
            config.log_level = LogLevel.DEBUG
            config.ui.debug_output = True
            config.ui.verbose_logging = True
            config.ui.step_by_step_display = True
            config.ui.reasoning_display = True
        
        return config
    
    def export_config(self, export_path: Path) -> bool:
        """Export configuration to a file.
        
        Args:
            export_path: Path to export file
            
        Returns:
            True if exported successfully, False otherwise
        """
        if not self.config:
            self.config = self.load_config()
        
        try:
            config_dict = asdict(self.config)
            config_dict = self._prepare_for_json(config_dict)
            
            with open(export_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
            
            self.logger.info(f"Configuration exported to {export_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error exporting config: {e}")
            return False
    
    def import_config(self, import_path: Path) -> bool:
        """Import configuration from a file.
        
        Args:
            import_path: Path to import file
            
        Returns:
            True if imported successfully, False otherwise
        """
        try:
            with open(import_path, 'r') as f:
                config_data = json.load(f)
            
            self.config = self._dict_to_config(config_data)
            
            # Validate imported config
            issues = self.config.validate()
            if issues:
                self.logger.warning(f"Imported config has issues: {issues}")
            
            self.save_config()
            self.logger.info(f"Configuration imported from {import_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error importing config: {e}")
            return False
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> HybridBrowserConfig:
        """Convert dictionary to configuration object."""
        # Handle enum conversions
        if "model" in config_dict and "provider" in config_dict["model"]:
            config_dict["model"]["provider"] = ModelProvider(config_dict["model"]["provider"])
        
        if "execution_mode" in config_dict:
            config_dict["execution_mode"] = ExecutionMode(config_dict["execution_mode"])
        
        if "log_level" in config_dict:
            config_dict["log_level"] = LogLevel(config_dict["log_level"])
        
        # Create configuration object
        # This would need proper dataclass deserialization in a full implementation
        config = HybridBrowserConfig()
        
        # Update with loaded values
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        return config
    
    def _prepare_for_json(self, data: Any) -> Any:
        """Prepare data for JSON serialization by converting enums."""
        if isinstance(data, dict):
            return {key: self._prepare_for_json(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._prepare_for_json(item) for item in data]
        elif isinstance(data, Enum):
            return data.value
        else:
            return data
    
    def _set_nested_value(self, obj: Any, key: str, value: Any):
        """Set nested value using dot notation."""
        keys = key.split('.')
        for k in keys[:-1]:
            obj = getattr(obj, k)
        setattr(obj, keys[-1], value)
    
    def _setup_logging(self) -> logging.Logger:
        """Setup logging for configuration manager."""
        logger = logging.getLogger("hybrid_config")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger


# Default configuration instances
DEFAULT_CONFIG = HybridBrowserConfig()

PERFORMANCE_CONFIG = HybridBrowserConfig()
PERFORMANCE_CONFIG.optimize_for_performance()

ACCURACY_CONFIG = HybridBrowserConfig()
ACCURACY_CONFIG.optimize_for_accuracy()

SAFETY_CONFIG = HybridBrowserConfig()
SAFETY_CONFIG.optimize_for_safety()

LOCAL_CONFIG = HybridBrowserConfig()
LOCAL_CONFIG.optimize_for_local_models()

# Model-specific configurations
CLAUDE_CONFIG = ModelConfig(
    provider=ModelProvider.ANTHROPIC,
    model_name="claude-3-5-sonnet-20241022",
    temperature=0.1,
    max_tokens=8000,
    context_window=200000,
    supports_vision=True,
    supports_tools=True
)

GPT4_CONFIG = ModelConfig(
    provider=ModelProvider.OPENAI,
    model_name="gpt-4o",
    temperature=0.1,
    max_tokens=8000,
    context_window=128000,
    supports_vision=True,
    supports_tools=True
)

DEEPSEEK_CONFIG = ModelConfig(
    provider=ModelProvider.DEEPSEEK,
    model_name="deepseek-r1",
    temperature=0.1,
    max_tokens=8000,
    context_window=64000,
    supports_vision=False,
    supports_tools=True
)

# Ollama model configurations for popular local models
OLLAMA_LLAMA3_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="llama3.1:8b",
    temperature=0.1,
    max_tokens=4000,
    context_window=8192,
    supports_vision=False,
    supports_tools=True,
    ollama_num_ctx=8192,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True
)

OLLAMA_LLAMA3_70B_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="llama3.1:70b",
    temperature=0.1,
    max_tokens=4000,
    context_window=8192,
    supports_vision=False,
    supports_tools=True,
    ollama_num_ctx=8192,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True,
    timeout=60  # Larger model needs more time
)

OLLAMA_MISTRAL_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="mistral:7b",
    temperature=0.1,
    max_tokens=4000,
    context_window=8192,
    supports_vision=False,
    supports_tools=True,
    ollama_num_ctx=8192,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True
)

OLLAMA_CODELLAMA_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="codellama:13b",
    temperature=0.1,
    max_tokens=4000,
    context_window=16384,
    supports_vision=False,
    supports_tools=True,
    ollama_num_ctx=16384,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True
)

OLLAMA_QWEN_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="qwen2.5:14b",
    temperature=0.1,
    max_tokens=4000,
    context_window=32768,
    supports_vision=False,
    supports_tools=True,
    ollama_num_ctx=32768,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True
)

OLLAMA_LLAVA_CONFIG = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="llava:13b",
    temperature=0.1,
    max_tokens=4000,
    context_window=4096,
    supports_vision=True,  # Vision-capable model
    supports_tools=True,
    ollama_num_ctx=4096,
    ollama_temperature=0.1,
    local_optimization=True,
    streaming=True
)


def get_config_manager() -> ConfigManager:
    """Get the global configuration manager instance."""
    if not hasattr(get_config_manager, '_instance'):
        get_config_manager._instance = ConfigManager()
    return get_config_manager._instance


def load_config() -> HybridBrowserConfig:
    """Load the configuration using the global manager."""
    return get_config_manager().load_config()


def save_config(config: HybridBrowserConfig) -> bool:
    """Save configuration using the global manager."""
    manager = get_config_manager()
    manager.config = config
    return manager.save_config()
