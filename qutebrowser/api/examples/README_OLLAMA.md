# Using Hybrid Autonomous Browser with Ollama Local Models

This guide shows you how to set up and use the Hybrid Autonomous Browser with local Ollama models for privacy, cost-effectiveness, and offline capabilities.

## 🚀 Quick Start

### 1. Check Environment
```bash
python -m qutebrowser.api.examples.ollama_examples check
```

### 2. Quick Setup (Automatic)
```bash
python -m qutebrowser.api.examples.ollama_examples setup
```

### 3. Test Your Setup
```bash
python -m qutebrowser.api.examples.ollama_examples test
```

### 4. Run Demo
```bash
python -m qutebrowser.api.examples.ollama_examples demo
```

## 📦 Manual Installation

### Step 1: Install Ollama

**macOS/Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**Windows:**
- Download from [ollama.ai](https://ollama.ai)
- Run the installer

### Step 2: Start Ollama Server
```bash
ollama serve
```

### Step 3: Pull Recommended Models

**For Speed (Recommended):**
```bash
ollama pull llama3.1:8b    # 4.7GB - Fast and efficient
```

**For Quality:**
```bash
ollama pull qwen2.5:14b    # 8.7GB - Best reasoning
```

**For Code Tasks:**
```bash
ollama pull codellama:13b  # 7.3GB - Great for technical tasks
```

**For Vision:**
```bash
ollama pull llava:13b      # 7.7GB - Can analyze images
```

## 🎯 Usage Examples

### Basic Usage
```python
from qutebrowser.api import HybridAutonomousBrowser

# Initialize with local model
browser = HybridAutonomousBrowser(
    model_type="llama3.1:8b"  # Uses local model automatically
)

# Execute a task
result = await browser.execute_complex_task(
    "Navigate to Python.org and find information about the latest version"
)
```

### Interactive Session
```python
# Start interactive session with local model
browser = HybridAutonomousBrowser(model_type="qwen2.5:14b")
browser.start_interactive_session()
```

### Optimized Configuration
```python
from qutebrowser.api import HybridBrowserConfig

# Create configuration optimized for local models
config = HybridBrowserConfig()
config.optimize_for_local_models()

browser = HybridAutonomousBrowser(
    model_type="llama3.1:8b",
    config=config
)
```

## 🔧 Available Commands

### Environment Management
```bash
# Check Ollama status and available models
python -m qutebrowser.api.examples.ollama_examples check

# Auto-setup with recommended models  
python -m qutebrowser.api.examples.ollama_examples setup

# Show model capabilities
python -m qutebrowser.api.examples.ollama_examples capabilities
```

### Testing
```bash
# Test all available models
python -m qutebrowser.api.examples.ollama_examples test

# Run demo with specific model
python -m qutebrowser.api.examples.ollama_examples demo --model llama3.1:8b

# Compare performance across models
python -m qutebrowser.api.examples.ollama_examples compare
```

### Setup Utilities
```bash
# Create detailed setup guide
python -m qutebrowser.api.examples.ollama_examples guide

# Check model management status
python -m qutebrowser.api.model_management --status
```

## 🎛️ Model Recommendations

### For Different Use Cases:

**🏃 Speed Priority:**
- `mistral:7b` (4.1GB) - Fastest responses
- `llama3.1:8b` (4.7GB) - Good balance

**🧠 Quality Priority:**
- `qwen2.5:14b` (8.7GB) - Best reasoning
- `llama3.1:70b` (40GB) - Highest quality (requires lots of RAM)

**💻 Technical Tasks:**
- `codellama:13b` (7.3GB) - Code-focused
- `qwen2.5:14b` (8.7GB) - Technical reasoning

**👁️ Vision Tasks:**
- `llava:13b` (7.7GB) - Can analyze screenshots

## ⚙️ Configuration Presets

### Local Model Preset
```python
from qutebrowser.api import ConfigManager

# Get configuration optimized for local models
config_manager = ConfigManager()
config = config_manager.create_preset_config("local")

browser = HybridAutonomousBrowser(config=config)
```

### Performance Optimizations

Local models are automatically optimized with:
- **Sequential Processing** - Better than parallel for local models
- **Aggressive Caching** - Reduces repeated model calls
- **Extended Timeouts** - More time for model responses
- **Progress Display** - Shows what's happening during slower operations
- **Pattern Learning** - Learns to improve efficiency over time

## 🔍 Troubleshooting

### Common Issues:

**❌ "Ollama not available"**
```bash
# Check if Ollama is running
ollama list

# Start Ollama if not running
ollama serve
```

**❌ "No models found"**
```bash
# Pull a basic model
ollama pull llama3.1:8b

# Verify it's available
ollama list
```

**❌ "Model is slow"**
- This is normal for local models
- Try smaller models like `mistral:7b`
- Ensure adequate RAM (8GB+ recommended)
- Consider SSD storage for better performance

**❌ "Out of memory"**
- Use smaller models (`7b` instead of `13b` or `70b`)
- Close other applications
- Adjust Ollama's memory settings

### Performance Tips:

1. **Start Small:** Begin with `llama3.1:8b` or `mistral:7b`
2. **Monitor Resources:** Use `htop` or Task Manager to monitor RAM/CPU
3. **SSD Storage:** Store models on SSD for faster loading
4. **Keep Alive:** Models stay loaded for 5 minutes by default (configurable)
5. **Single Tasks:** Local mode runs one task at a time for stability

## 📊 Performance Comparison

Run a performance comparison to find the best model for your system:

```bash
python -m qutebrowser.api.examples.ollama_examples compare
```

This will test all available models with the same task and show:
- Response times
- Success rates  
- Quality assessments
- Resource usage

## 🔒 Privacy Benefits

Local models provide:
- **Complete Privacy** - No data sent to external servers
- **Offline Operation** - Works without internet
- **Cost Effective** - No API fees after initial setup
- **Full Control** - Customize model behavior and data handling

## 🚀 Advanced Usage

### Custom Model Configuration
```python
from qutebrowser.api import ModelConfig, ModelProvider

config = ModelConfig(
    provider=ModelProvider.OLLAMA,
    model_name="your-custom-model",
    ollama_host="http://localhost:11434",
    ollama_num_ctx=8192,  # Context window
    ollama_temperature=0.1,  # Creativity level
    local_optimization=True
)
```

### Multiple Model Fallback
```python
config = HybridBrowserConfig()
config.model.fallback_models = [
    "llama3.1:8b",      # Primary
    "mistral:7b",       # Fallback 1  
    "claude-3-5-sonnet-20241022"  # Cloud fallback
]
```

## 📚 Next Steps

1. **Explore Examples:** Try different models with various tasks
2. **Customize Configuration:** Adjust settings for your use case
3. **Monitor Performance:** Use built-in performance tracking
4. **Contribute:** Share your experiences and optimizations

For more advanced features, see the main [README.md](../README.md) and explore the full API documentation.
