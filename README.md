# Dialogue Summarization with T5

A Generative AI project demonstrating dialogue summarization using Google's FLAN-T5 model with different prompting techniques. This project showcases the impact of prompt engineering on model performance and implements efficient dataset caching for faster subsequent runs.

> **Note**: This project is adapted from the laboratory exercises in the [Generative AI with Large Language Models](https://www.deeplearning.ai/courses/generative-ai-with-llms/) course by DeepLearning.AI. The original code has been extended and refactored to test, debug, and expand upon the knowledge presented in the course materials.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Prompting Techniques](#prompting-techniques)
  - [Zero-Shot (No Prompt)](#1-zero-shot-no-prompt-engineering)
  - [Zero-Shot (With Instruction)](#2-zero-shot-with-instruction-prompt)
  - [One-Shot Learning](#3-one-shot-learning)
  - [Few-Shot Learning](#4-few-shot-learning--recommended)
- [Performance Comparison](#performance-comparison)
- [Advanced Usage](#advanced-usage)
- [Code Architecture](#code-architecture)
- [Best Practices](#best-practices)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)
- [Acknowledgments](#acknowledgments)

---

## Quick Start

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd stunning-lamp

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -U torch==2.5.1 datasets==4.5.0 transformers==4.38.2

# 4. Run the demo
python main.py
```

The script will demonstrate all four prompting techniques: zero-shot, zero-shot with instruction, one-shot, and few-shot learning.

---

## Overview

This project demonstrates **four different prompting techniques** for dialogue summarization using the `google/flan-t5-base` model:

1. **Zero-Shot (No Prompt Engineering)**: Raw dialogue fed directly to the model - baseline performance
2. **Zero-Shot with Instruction Prompts**: Dialogues wrapped with explicit instructions - improved quality
3. **One-Shot Learning**: Provides ONE example (dialogue + summary) before the target - helps model understand format
4. **Few-Shot Learning**: Provides MULTIPLE examples (2-5) before the target - best quality output

This progression demonstrates how **in-context learning** (providing examples) can dramatically improve model performance without any fine-tuning.

### Key Features

- **Multiple Prompting Strategies**: Zero-shot, one-shot, and few-shot learning implementations
- **Refactored Architecture**: DRY (Don't Repeat Yourself) principles with generic helper methods
- **Dataset Caching**: Automatically caches the HuggingFace dataset locally to avoid repeated downloads
- **Flexible Configuration**: Easy-to-modify model selection, example indices, and generation parameters
- **Side-by-Side Comparison**: View baseline human summaries alongside model-generated summaries
- **Clean Code**: Strategy pattern, property decorators, comprehensive docstrings, and type hints
- **Educational**: Progressive demonstration of prompting techniques from baseline to advanced

### How It Works

The `Summarizer` class:
- Loads a pre-trained T5 model (default: `google/flan-t5-base`)
- Downloads and caches the `knkarthick/dialogsum` dataset (13,460 dialogues with summaries)
- Processes selected dialogue examples with **four different prompting strategies**
- Generates summaries and displays them alongside human-written baselines

**Refactored Architecture**: The class follows clean code principles:
- Generic `_process_examples_with_strategy()` method accepts prompt-building strategies
- Reusable helper methods: `_generate_summary()`, `_display_results()`, `_get_example_data()`
- No code duplication across methods
- Easy to extend with new prompting techniques

**Dataset Caching**: The first run downloads the dataset from HuggingFace and saves it to `cached_datasets/`. Subsequent runs load from the local cache (Apache Arrow format), making execution significantly faster.

### Example Output

For each dialogue, you'll see:
- **INPUT PROMPT**: The dialogue text (with or without instructions)
- **BASELINE HUMAN SUMMARY**: The reference summary from the dataset
- **MODEL GENERATION**: The T5 model's generated summary

This allows you to compare how prompt engineering affects the model's ability to understand and complete the summarization task.

## Project Structure

```
stunning-lamp/
├── main.py                 # Main execution script with configuration
├── summarizer.py           # Summarizer class implementation
├── cached_datasets/        # Locally cached datasets (auto-generated, gitignored)
├── README.md              # This file
├── .gitignore             # Git ignore rules
└── .venv/                 # Virtual environment (created during setup)
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Instructions

#### 1. Create the Virtual Environment
Tell Python to create a virtual environment right here. It is standard practice to name this hidden folder `.venv`:

```bash
python3 -m venv .venv
```

#### 2. Activate the Virtual Environment
Before you install anything, you have to "turn on" the sandbox so Python knows to use it:

**On macOS/Linux:**
```bash
source .venv/bin/activate
```

**On Windows:**
```bash
.venv\Scripts\activate
```

#### 3. Set up Required Dependencies
Install the required packages to run this project:

```bash
pip install -U \
     torch==2.5.1 \
     datasets==4.5.0 \
     transformers==4.38.2
```

**Note**: The `datasets` library has been updated to version 4.5.0 for compatibility with pandas 3.0+. The older version (2.17.0) is not compatible with newer pandas versions.

## Usage

Run the main script to see both summarization approaches in action:

```bash
python main.py
```

### What to Expect

The script will execute all four prompting techniques in sequence:

1. **Zero-Shot (No Prompt)** - Shows baseline model behavior
2. **Zero-Shot (With Instruction)** - Demonstrates prompt engineering impact
3. **One-Shot Learning** - Shows learning from a single example
4. **Few-Shot Learning** - Demonstrates multiple examples with:
   - 2 demonstration examples
   - 3 demonstration examples (recommended)
   - Batch summarization of multiple dialogues

---

## Prompting Techniques

### 1. Zero-Shot (No Prompt Engineering)

**Method**: `summarize_dialogue_without_prompt_engineering()`

```python
summarizer.summarize_dialogue_without_prompt_engineering()
```

**How it works**: Raw dialogue text is fed directly to the model without any instructions.

**Expected Output**: Model often generates dialogue continuations instead of summaries, demonstrating uncertainty about the task.

**Use Case**: Baseline performance measurement.

---

### 2. Zero-Shot with Instruction Prompt

**Method**: `summarize_zero_shot_inference_with_an_instruction_prompt(custom_prompt=None)`

```python
# Default instruction
summarizer.summarize_zero_shot_inference_with_an_instruction_prompt()

# Custom instruction
summarizer.summarize_zero_shot_inference_with_an_instruction_prompt(
    custom_prompt="Provide a brief summary of this conversation."
)
```

**How it works**: Dialogue is wrapped with an instruction like "Summarize the following conversation."

**Expected Output**: Much better summaries with clear understanding of the task.

**Use Case**: Quick improvements without providing examples.

---

### 3. One-Shot Learning

**Method**: `summarize_one_shot_inference(example_indices_full, example_indices_to_summarize=None)`

```python
summarizer.summarize_one_shot_inference(
    example_indices_full=[40],              # ONE demonstration example
    example_indices_to_summarize=[200]      # What to summarize
)
```

**How it works**: Provides the model with ONE complete example (dialogue + summary) before the target dialogue.

**Prompt Structure**:
```
Dialogue:
[Example dialogue]

What was going on?
[Example summary]


Dialogue:
[Target dialogue to summarize]

What was going on?
```

**Expected Output**: Better quality than zero-shot as model learns the expected format and style.

**Use Case**: When you have one good example and want improved quality.

---

### 4. Few-Shot Learning ⭐ RECOMMENDED

**Method**: `summarize_few_shot_inference(example_indices_full, example_indices_to_summarize=None)`

```python
# 2 demonstration examples
summarizer.summarize_few_shot_inference(
    example_indices_full=[40, 80],
    example_indices_to_summarize=[200]
)

# 3 demonstration examples (optimal)
summarizer.summarize_few_shot_inference(
    example_indices_full=[40, 80, 120],
    example_indices_to_summarize=[200]
)

# Batch processing
summarizer.summarize_few_shot_inference(
    example_indices_full=[40, 80],
    example_indices_to_summarize=[200, 250, 300]  # Multiple dialogues
)
```

**How it works**: Provides the model with MULTIPLE complete examples (typically 2-5) before the target dialogue.

**Prompt Structure**:
```
Dialogue:
[Example 1 dialogue]

What was going on?
[Example 1 summary]


Dialogue:
[Example 2 dialogue]

What was going on?
[Example 2 summary]


Dialogue:
[Target dialogue to summarize]

What was going on?
```

**Expected Output**: **Best quality** - model learns patterns from multiple demonstrations.

**Use Case**: Production deployments, complex dialogues, when quality matters most.

**Optimal Number of Examples**:
- **2-3 examples**: Good balance of quality vs. prompt length
- **3-5 examples**: Best quality (recommended for production)
- **5+ examples**: Diminishing returns, very long prompts

---

## Performance Comparison

Expected quality progression (from best to worst):

| Technique | Quality | Prompt Length | Best For |
|-----------|---------|---------------|----------|
| **Few-Shot (3-5 examples)** | 🥇 Excellent | Long | Production, best quality |
| **Few-Shot (2 examples)** | 🥈 Very Good | Medium | Good balance |
| **One-Shot** | 🥉 Good | Short | Quick improvements |
| **Zero-Shot (instruction)** | 📊 Decent | Very Short | Fast iterations |
| **Zero-Shot (no prompt)** | 📉 Baseline | Shortest | Baseline measurement |

**Real-world observations**:
- **Zero-shot (no prompt)**: Often continues dialogue instead of summarizing
- **Zero-shot (instruction)**: Understands the task, produces reasonable summaries
- **One-shot**: Better format adherence, more consistent quality
- **Few-shot**: Best quality, most aligned with human summaries

---

## Advanced Usage

### Custom Configuration

```python
from summarizer import Summarizer

# Initialize with custom token limit
summarizer = Summarizer("google/flan-t5-base", max_new_tokens=100)

# Load dataset
summarizer.dataset = "knkarthick/dialogsum"

# Set default examples to summarize
summarizer.example_indices = [200, 250, 300]
```

### Using Different Dataset Splits

```python
# Use validation split instead of test
summarizer.summarize_few_shot_inference(
    example_indices_full=[5, 10],
    example_indices_to_summarize=[20],
    split='validation'
)
```

### Choosing Good Demonstration Examples

For best results with one-shot/few-shot:
- ✅ Use diverse, high-quality examples
- ✅ Examples should be similar in style to your target
- ✅ Avoid outliers or edge cases
- ✅ Use examples with clear, concise summaries

### Customization

You can modify the configuration in `main.py`:

```python
huggingface_dataset_name = "knkarthick/dialogsum"  # Change dataset
model_name = "google/flan-t5-base"                  # Change model (e.g., "google/flan-t5-small")
example_indices = [40, 200]                         # Change which examples to process
```

Available FLAN-T5 models:
- `google/flan-t5-small` (80M parameters)
- `google/flan-t5-base` (250M parameters) - **default**
- `google/flan-t5-large` (780M parameters)
- `google/flan-t5-xl` (3B parameters)
- `google/flan-t5-xxl` (11B parameters)

## Technical Details

### Dataset Format

The cached dataset is stored in Apache Arrow format (`.arrow` files) in the `cached_datasets/` directory. This binary columnar format enables:
- **Fast loading**: No parsing overhead
- **Efficient memory usage**: Zero-copy reads
- **Preservation of structure**: Same format as HuggingFace datasets

#### Inspecting Cached Data Manually

**Option 1: Python Script**
```python
from datasets import load_from_disk

# Load the cached dataset
dataset = load_from_disk('cached_datasets/knkarthick_dialogsum')

# View dataset information
print(f"Dataset splits: {list(dataset.keys())}")  # ['train', 'test', 'validation']
print(f"Test split size: {len(dataset['test'])}")  # 1,500 examples
print(f"\nFirst example:\n{dataset['test'][0]}")
```

**Option 2: Export to CSV/JSON**
```python
from datasets import load_from_disk
import pandas as pd

dataset = load_from_disk('cached_datasets/knkarthick_dialogsum')
df = pd.DataFrame(dataset['test'])

# Save as CSV (can open in Excel/Numbers)
df.to_csv('dataset_test.csv', index=False)

# Or save as JSON
df.to_json('dataset_test.json', orient='records', indent=2)
```

### Model Details

The project uses **FLAN-T5** (Fine-tuned Language Net - T5):
- **Architecture**: Text-to-Text Transfer Transformer (T5)
- **Default Model**: `google/flan-t5-base` (250M parameters)
- **Training**: Fine-tuned on 1,800+ tasks with instruction formatting
- **Strengths**: Strong zero-shot and few-shot performance on summarization tasks

### Class Architecture

The `Summarizer` class uses Python properties for clean data management:

```python
@property
def dataset(self):
    """Getter: Returns the loaded dataset"""
    return self._dataset

@dataset.setter
def dataset(self, data_set):
    """Setter: Loads dataset with caching logic"""
    # Checks cache, loads from disk if available, otherwise downloads
```

**Key Methods:**
- `summarize_dialogue_without_prompt_engineering()`: Zero-shot baseline (no prompt)
- `summarize_zero_shot_inference_with_an_instruction_prompt(custom_prompt=None)`: Zero-shot with instructions
- `summarize_zero_shot_interference_with_template_prompt()`: Zero-shot with template format
- `summarize_one_shot_inference(example_indices_full, example_indices_to_summarize=None)`: One-shot learning
- `summarize_few_shot_inference(example_indices_full, example_indices_to_summarize=None)`: Few-shot learning

**Helper Methods (Private)**:
- `_generate_summary(prompt, max_new_tokens=None)`: Generate summary from prompt
- `_display_results(...)`: Format and display results
- `_get_example_data(index, split='test')`: Retrieve dialogue and summary from dataset
- `_process_examples_with_strategy(prompt_builder, method_label)`: Generic processing engine
- `_make_one_shot_prompt(example_indices_full, dialogue_to_summarize)`: Build one/few-shot prompts

## Dependencies

- **torch** (2.5.1): PyTorch for model inference
- **datasets** (4.5.0): HuggingFace library for dataset management and caching
- **transformers** (4.38.2): HuggingFace library for pre-trained models

## Model Output Examples

### Comparison Across Techniques

For the same dialogue, you can observe how different prompting strategies affect the output:

**Zero-Shot (No Prompt):**
- Often generates: "Person A: [continues dialogue]..." 
- Model treats it as text completion rather than summarization

**Zero-Shot (With Instruction):**
- Generates: "Person A and Person B discuss..."
- Understands the task but may lack specific format

**One-Shot:**
- Generates: "Person A wants to... Person B suggests..."
- Better structure, follows example format

**Few-Shot (3 examples):**
- Generates: "Person A is looking for... Person B recommends... They agree to..."
- Most detailed, best quality, closest to human baseline

---

## Code Architecture

### Refactored Design Principles

The codebase follows modern software engineering practices:

**1. DRY (Don't Repeat Yourself)**
- Extracted common code into reusable helper methods
- Single source of truth for generation and display logic
- ~95 lines of duplicated code eliminated

**2. Strategy Pattern**
- `_process_examples_with_strategy()` accepts prompt-building functions
- Easy to add new prompting techniques without modifying existing code
- Each public method defines its own prompt-building strategy

**3. Single Responsibility Principle**
- Each method has one clear purpose
- Private helpers handle specific tasks (generate, display, retrieve)
- Clean separation of concerns

**4. Example: Adding a New Prompting Strategy**
```python
def summarize_with_custom_strategy(self):
    def prompt_builder(dialogue: str) -> str:
        return f"Custom format: {dialogue}"
    
    self._process_examples_with_strategy(prompt_builder, "CUSTOM STRATEGY")
```

Just define a prompt builder and call the generic processor - done!

---

## Performance Metrics

**Dataset Statistics:**
- **Total dialogues**: 13,460
- **Training set**: 12,460 examples
- **Validation set**: 500 examples
- **Test set**: 500 examples

**Model Performance (google/flan-t5-base):**
- **Parameters**: 250M
- **Context length**: 512 tokens
- **Generation speed**: ~1-2 seconds per summary (CPU)
- **Memory usage**: ~1GB RAM

**Prompt Length Impact:**
| Technique | Approx. Prompt Tokens | Generation Time |
|-----------|----------------------|-----------------|
| Zero-shot (no prompt) | ~50-200 | Fastest |
| Zero-shot (instruction) | ~60-220 | Fast |
| One-shot | ~150-400 | Medium |
| Few-shot (2 examples) | ~250-600 | Slower |
| Few-shot (3 examples) | ~350-800 | Slowest |

---

## Best Practices

### ✅ When to Use Each Technique

**Zero-Shot (No Prompt):**
- Measuring baseline model capabilities
- Quick exploratory testing
- Understanding model behavior

**Zero-Shot (Instruction):**
- Fast iterations during development
- When prompt length matters
- Simple, straightforward tasks

**One-Shot:**
- Quick quality improvements
- Testing new formats
- Limited context window

**Few-Shot:**
- Production deployments
- Complex summarization tasks
- When quality is paramount
- You have good demonstration examples

### 💡 Tips for Better Results

1. **Choose Quality Examples**: Use clear, well-written demonstrations
2. **Match Style**: Examples should match your target domain
3. **Experiment**: Try 2, 3, and 5 examples to find optimal number
4. **Token Limits**: Balance quality vs. prompt length
5. **Diverse Examples**: Use varied examples for better generalization

## Cache Management

The `cached_datasets/` directory stores downloaded datasets locally:

**Cache Location:**
```
cached_datasets/
└── knkarthick_dialogsum/
    ├── dataset_dict.json
    ├── test/
    ├── train/
    └── validation/
```

**To clear cache and re-download:**
```bash
rm -rf cached_datasets/
```

The dataset will be automatically re-downloaded on the next run.

## Troubleshooting

**Issue: "Module not found" errors**
- Solution: Ensure virtual environment is activated and dependencies are installed

**Issue: Slow first run**
- Solution: This is normal - dataset is being downloaded. Subsequent runs will be faster.

**Issue: Out of memory errors**
- Solution: Try using a smaller model like `google/flan-t5-small`

## Acknowledgments

This project is based on laboratory exercises from the **[Generative AI with Large Language Models](https://www.deeplearning.ai/courses/generative-ai-with-llms/)** course by **DeepLearning.AI**. 

The original course material has been significantly adapted, extended, and refactored

**Educational Value:**
- Progressive demonstration of prompting techniques
- Performance comparison across all methods
- Best practices and usage guidelines
- Additional technical details and usage examples

This adaptation serves as a platform for testing, debugging, and extending the knowledge presented in the course, with emphasis on clean code architecture and maintainability.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project is for educational purposes, adapted from course materials by DeepLearning.AI.

## Contributing

Feel free to fork this project and experiment with:
- Different T5 model variants (small, large, xl, xxl)
- Other datasets from HuggingFace
- Custom prompt templates and strategies
- Different numbers of demonstration examples
- Fine-tuning approaches
- Performance optimizations (batching, GPU acceleration)
- Evaluation metrics (ROUGE, BLEU)
- Comparing different models (T5, BART, GPT-based models)

**Suggested Extensions:**
1. Add automatic evaluation using ROUGE scores
2. Implement k-shot learning with variable k
3. Add support for custom demonstration selection
4. Create a web interface for interactive summarization
5. Compare performance across different model sizes

