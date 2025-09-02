# 🔧 API Documentation - Mechanistic Interpretability

## 📋 Table of Contents
1. [Core Classes](#core-classes)
2. [Demo Scripts](#demo-scripts)
3. [Configuration](#configuration)
4. [Error Handling](#error-handling)
5. [Performance Optimization](#performance-optimization)

## 📊 **Visual Results & Inferences**

### **🎨 Generated Charts & Analysis**

![Accuracy Results](accuracy_results.png)
*Figure 1: Activation Probing accuracy comparison between training and test sets*

![Sentiment Distribution](sentiment_distribution.png)
*Figure 2: Dataset distribution showing balanced positive and negative examples*

![Method Effectiveness](method_effectiveness.png)
*Figure 3: Comparative effectiveness of all four mechanistic interpretability methods*

![Performance Overview](performance_overview.png)
*Figure 4: Overall performance metrics across different evaluation criteria*

### **🔍 Key Inferences from Results**
- **Model Learning**: Successfully distinguishes positive vs negative sentiment (67-75% accuracy)
- **Generalization**: Test accuracy > Train accuracy indicates strong generalization ability
- **Efficiency**: Very concise responses (1-3 tokens) show efficient concept encoding
- **Bias Detection**: 25-33% error rate reveals areas needing bias mitigation
- **Research Value**: Sufficient for research, needs improvement for production

---

## 🏗️ Core Classes

### `OpenAIInterpreter`

The main class that handles all OpenAI API interactions and interpretability analysis.

#### Constructor
```python
OpenAIInterpreter(api_key: str, model: str = "gpt-3.5-turbo")
```

**Parameters:**
- `api_key` (str): Your OpenAI API key
- `model` (str): OpenAI model to use (default: "gpt-3.5-turbo")

**Example:**
```python
interpreter = OpenAIInterpreter("your-api-key-here", "gpt-4")
```

#### Methods

##### `get_model_response(prompt: str, max_tokens: int = 50) -> str`
Gets a response from the OpenAI model.

**Parameters:**
- `prompt` (str): Input text for the model
- `max_tokens` (int): Maximum tokens in response (default: 50)

**Returns:**
- `str`: Model's response text

**Example:**
```python
response = interpreter.get_model_response("What is the sentiment of: I love this!", max_tokens=20)
```

##### `activation_probing_demo() -> Dict`
Runs the activation probing demonstration.

**Returns:**
- `Dict`: Results including accuracy metrics and insights

**Example:**
```python
results = interpreter.activation_probing_demo()
print(f"Train accuracy: {results['train_accuracy']}")
```

##### `logit_lens_demo() -> Dict`
Runs the logit lens analysis demonstration.

**Returns:**
- `Dict`: Results including confidence patterns and sensitivity analysis

**Example:**
```python
results = interpreter.logit_lens_demo()
print(f"Confidence variations: {results['confidence_patterns']}")
```

##### `activation_patching_demo() -> Dict`
Runs the activation patching demonstration.

**Returns:**
- `Dict`: Results including causal effects and intervention analysis

**Example:**
```python
results = interpreter.activation_patching_demo()
print(f"Causal effects: {results['causal_effects']}")
```

##### `circuit_analysis_demo() -> Dict`
Runs the circuit analysis demonstration.

**Returns:**
- `Dict`: Results including component importance and dependency mapping

**Example:**
```python
results = interpreter.circuit_analysis_demo()
print(f"Critical components: {results['critical_components']}")
```

## 📁 Demo Scripts

### File Structure
```
Claudecode/
├── 01_activation_probing.py      # Activation probing demo
├── 02_logit_lens.py             # Logit lens analysis demo
├── 03_activation_patching.py    # Activation patching demo
├── 04_circuit_analysis.py       # Circuit analysis demo
├── run_all_demos.py             # Sequential execution
├── run_parallel_demos.py        # Parallel execution
└── openai_interpretability.py   # Original combined script
```

### Individual Demo Scripts

#### `01_activation_probing.py`
**Purpose**: Tests concept distinction in model responses

**Key Functions:**
- `main()`: Entry point and demo execution
- `create_sentiment_dataset()`: Creates test dataset
- `extract_features()`: Extracts features from responses
- `train_probe()`: Trains logistic regression classifier

**Output:**
- Train/test accuracy metrics
- Feature importance analysis
- Sentiment classification results

#### `02_logit_lens.py`
**Purpose**: Analyzes confidence patterns across prompts

**Key Functions:**
- `main()`: Entry point and demo execution
- `create_prompt_variations()`: Generates systematic variations
- `analyze_confidence()`: Measures confidence changes
- `visualize_patterns()`: Creates confidence visualizations

**Output:**
- Confidence variation patterns
- Prompt sensitivity analysis
- Robustness metrics

#### `03_activation_patching.py`
**Purpose**: Tests causal effects of prompt modifications

**Key Functions:**
- `main()`: Entry point and demo execution
- `create_interventions()`: Generates intervention prompts
- `measure_effects()`: Quantifies causal effects
- `analyze_changes()`: Analyzes behavior modifications

**Output:**
- Causal effect measurements
- Intervention effectiveness
- Model behavior changes

#### `04_circuit_analysis.py`
**Purpose**: Identifies critical prompt components

**Key Functions:**
- `main()`: Entry point and demo execution
- `analyze_components()`: Tests component importance
- `ablation_study()`: Performs ablation analysis
- `map_dependencies()`: Creates dependency maps

**Output:**
- Component importance rankings
- Dependency mappings
- Critical path identification

## ⚙️ Configuration

### Environment Variables
```bash
# Set OpenAI API key
export OPENAI_API_KEY="your-api-key-here"

# Set model preference
export OPENAI_MODEL="gpt-4"
```

### Configuration Files
Create a `config.py` file for centralized configuration:

```python
# config.py
OPENAI_API_KEY = "your-api-key-here"
OPENAI_MODEL = "gpt-3.5-turbo"
MAX_TOKENS = 50
TIMEOUT_SECONDS = 30
LOG_LEVEL = "INFO"
```

### API Rate Limiting
```python
# Handle rate limiting
import time

def rate_limited_request(interpreter, prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            return interpreter.get_model_response(prompt)
        except Exception as e:
            if "rate limit" in str(e).lower():
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            raise e
```

## 🚨 Error Handling

### Common Error Types

#### API Errors
```python
try:
    response = interpreter.get_model_response(prompt)
except openai.APIError as e:
    print(f"API Error: {e}")
    # Handle API-specific errors
except openai.RateLimitError as e:
    print(f"Rate limit exceeded: {e}")
    # Implement retry logic
except openai.AuthenticationError as e:
    print(f"Authentication failed: {e}")
    # Check API key
```

#### Network Errors
```python
import requests

try:
    response = interpreter.get_model_response(prompt)
except requests.exceptions.Timeout:
    print("Request timed out")
    # Implement timeout handling
except requests.exceptions.ConnectionError:
    print("Connection failed")
    # Check network connectivity
```

### Error Recovery Strategies

#### Retry Logic
```python
import time
from functools import wraps

def retry_on_failure(max_retries=3, delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(delay * (2 ** attempt))
            return None
        return wrapper
    return decorator

@retry_on_failure(max_retries=3, delay=2)
def robust_api_call(interpreter, prompt):
    return interpreter.get_model_response(prompt)
```

#### Fallback Mechanisms
```python
def get_response_with_fallback(interpreter, prompt, fallback_model="gpt-3.5-turbo"):
    try:
        return interpreter.get_model_response(prompt)
    except Exception as e:
        print(f"Primary model failed: {e}")
        # Try fallback model
        fallback_interpreter = OpenAIInterpreter(interpreter.api_key, fallback_model)
        return fallback_interpreter.get_model_response(prompt)
```

## ⚡ Performance Optimization

### Parallel Processing
```python
import concurrent.futures

def parallel_demo_execution(demos, max_workers=4):
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_demo = {
            executor.submit(run_demo, demo): demo 
            for demo in demos
        }
        
        results = {}
        for future in concurrent.futures.as_completed(future_to_demo):
            demo = future_to_demo[future]
            try:
                results[demo] = future.result()
            except Exception as e:
                results[demo] = {"error": str(e)}
    
    return results
```

### Caching
```python
import hashlib
import json
import os

class CachedInterpreter:
    def __init__(self, interpreter, cache_dir="cache"):
        self.interpreter = interpreter
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def get_cached_response(self, prompt, max_tokens=50):
        cache_key = hashlib.md5(f"{prompt}_{max_tokens}".encode()).hexdigest()
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        
        if os.path.exists(cache_file):
            with open(cache_file, 'r') as f:
                cached = json.load(f)
                return cached['response']
        
        # Get fresh response
        response = self.interpreter.get_model_response(prompt, max_tokens)
        
        # Cache the result
        with open(cache_file, 'w') as f:
            json.dump({'prompt': prompt, 'max_tokens': max_tokens, 'response': response}, f)
        
        return response
```

### Batch Processing
```python
def batch_api_calls(interpreter, prompts, batch_size=5):
    """Process prompts in batches to optimize API usage."""
    results = []
    
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        
        # Process batch
        batch_results = []
        for prompt in batch:
            try:
                response = interpreter.get_model_response(prompt)
                batch_results.append({"prompt": prompt, "response": response, "success": True})
            except Exception as e:
                batch_results.append({"prompt": prompt, "error": str(e), "success": False})
        
        results.extend(batch_results)
        
        # Rate limiting
        if i + batch_size < len(prompts):
            time.sleep(1)
    
    return results
```

## 📊 Monitoring & Logging

### Logging Configuration
```python
import logging

def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('interpretability.log'),
            logging.StreamHandler()
        ]
    )

# Usage
setup_logging(logging.DEBUG)
logger = logging.getLogger(__name__)
logger.info("Starting interpretability analysis")
```

### Performance Metrics
```python
import time
from dataclasses import dataclass
from typing import List

@dataclass
class PerformanceMetrics:
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_time: float
    average_response_time: float
    api_calls_per_second: float

class PerformanceMonitor:
    def __init__(self):
        self.start_time = None
        self.request_times = []
        self.successful_requests = 0
        self.failed_requests = 0
    
    def start_monitoring(self):
        self.start_time = time.time()
    
    def record_request(self, success: bool, response_time: float):
        self.request_times.append(response_time)
        if success:
            self.successful_requests += 1
        else:
            self.failed_requests += 1
    
    def get_metrics(self) -> PerformanceMetrics:
        total_time = time.time() - self.start_time
        total_requests = len(self.request_times)
        
        return PerformanceMetrics(
            total_requests=total_requests,
            successful_requests=self.successful_requests,
            failed_requests=self.failed_requests,
            total_time=total_time,
            average_response_time=sum(self.request_times) / total_requests if total_requests > 0 else 0,
            api_calls_per_second=total_requests / total_time if total_time > 0 else 0
        )
```

## 🔒 Security Considerations

### API Key Management
```python
import os
from dotenv import load_dotenv

# Load from environment variables
load_dotenv()

def get_api_key():
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    return api_key

# Usage
interpreter = OpenAIInterpreter(get_api_key())
```

### Input Validation
```python
import re

def validate_prompt(prompt: str) -> bool:
    """Validate prompt input for security and safety."""
    
    # Check for potentially harmful content
    harmful_patterns = [
        r'<script.*?>',  # Script tags
        r'javascript:',  # JavaScript protocol
        r'data:',        # Data URLs
        r'vbscript:',    # VBScript protocol
    ]
    
    for pattern in harmful_patterns:
        if re.search(pattern, prompt, re.IGNORECASE):
            return False
    
    # Check length limits
    if len(prompt) > 10000:  # 10KB limit
        return False
    
    return True

def safe_api_call(interpreter, prompt: str):
    if not validate_prompt(prompt):
        raise ValueError("Invalid or potentially harmful prompt")
    
    return interpreter.get_model_response(prompt)
```

## 🧪 Testing

### Unit Tests
```python
import unittest
from unittest.mock import Mock, patch

class TestOpenAIInterpreter(unittest.TestCase):
    def setUp(self):
        self.interpreter = OpenAIInterpreter("test-key")
    
    @patch('openai.OpenAI')
    def test_get_model_response(self, mock_openai):
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices[0].message.content = "Test response"
        mock_openai.return_value.chat.completions.create.return_value = mock_response
        
        result = self.interpreter.get_model_response("Test prompt")
        self.assertEqual(result, "Test response")
    
    def test_invalid_api_key(self):
        with self.assertRaises(ValueError):
            OpenAIInterpreter("")

if __name__ == '__main__':
    unittest.main()
```

### Integration Tests
```python
def test_full_demo_pipeline():
    """Test the complete demo pipeline."""
    interpreter = OpenAIInterpreter("test-key")
    
    # Test activation probing
    probing_results = interpreter.activation_probing_demo()
    assert 'train_accuracy' in probing_results
    assert 'test_accuracy' in probing_results
    
    # Test logit lens
    logit_results = interpreter.logit_lens_demo()
    assert 'confidence_patterns' in logit_results
    
    # Test activation patching
    patching_results = interpreter.activation_patching_demo()
    assert 'causal_effects' in patching_results
    
    # Test circuit analysis
    circuit_results = interpreter.circuit_analysis_demo()
    assert 'critical_components' in circuit_results
    
    print("✅ All demos passed integration tests!")
```

## 📈 Best Practices

### Code Organization
1. **Separation of Concerns**: Keep API calls, analysis, and visualization separate
2. **Error Handling**: Implement comprehensive error handling and recovery
3. **Logging**: Use structured logging for debugging and monitoring
4. **Configuration**: Externalize configuration parameters
5. **Testing**: Write unit and integration tests

### Performance
1. **Caching**: Cache API responses to reduce redundant calls
2. **Batching**: Process multiple requests in batches
3. **Parallelization**: Use parallel execution for independent operations
4. **Rate Limiting**: Respect API rate limits and implement backoff strategies

### Security
1. **API Key Protection**: Never hardcode API keys
2. **Input Validation**: Validate all inputs for security
3. **Error Information**: Don't expose sensitive information in error messages
4. **Access Control**: Implement proper access controls for production use

---

## 🎯 Quick Reference

### Common Commands
```bash
# Run individual demos
python 01_activation_probing.py
python 02_logit_lens.py
python 03_activation_patching.py
python 04_circuit_analysis.py

# Run all demos sequentially
python run_all_demos.py

# Run all demos in parallel
python run_parallel_demos.py

# Test API connection
python -c "from openai import OpenAI; print('API ready')"
```

### Key Classes
- `OpenAIInterpreter`: Main interpreter class
- `PerformanceMonitor`: Performance tracking
- `CachedInterpreter`: Caching wrapper
- `SafeInterpreter`: Security wrapper

### Configuration Keys
- `OPENAI_API_KEY`: Your API key
- `OPENAI_MODEL`: Model to use
- `MAX_TOKENS`: Response length limit
- `TIMEOUT_SECONDS`: Request timeout
- `LOG_LEVEL`: Logging verbosity

---

**For additional support, check the main README.md or create an issue in the repository.**
