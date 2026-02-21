# Dialogue Summarization with T5

A Generative AI project demonstrating dialogue summarization using Google's FLAN-T5 model with different prompting techniques. This project showcases the impact of prompt engineering on model performance and implements efficient dataset caching for faster subsequent runs.

> **Note**: This project is adapted from the laboratory exercises in the [Generative AI with Large Language Models](https://www.deeplearning.ai/courses/generative-ai-with-llms/) course by DeepLearning.AI. The original code has been extended and refactored to test, debug, and expand upon the knowledge presented in the course materials.

## Overview

This project compares two approaches to dialogue summarization using the `google/flan-t5-base` model:

1. **Without Prompt Engineering**: Raw dialogue is fed directly to the model without instructions, demonstrating baseline performance
2. **Zero-Shot Inference with Instruction Prompts**: Dialogues are wrapped with explicit instructions ("Summarize the following conversation..."), significantly improving summary quality

### Key Features

- **Dataset Caching**: Automatically caches the HuggingFace dataset locally to avoid repeated downloads
- **Flexible Configuration**: Easy-to-modify model selection and example indices
- **Side-by-Side Comparison**: View baseline human summaries alongside model-generated summaries with both approaches
- **Clean Architecture**: Proper separation of concerns with property decorators (getters/setters) and comprehensive docstrings
- **Educational**: Clear demonstration of how prompt engineering affects model performance

### How It Works

The `Summarizer` class:
- Loads a pre-trained T5 model (default: `google/flan-t5-base`)
- Downloads and caches the `knkarthick/dialogsum` dataset (13,460 dialogues with summaries)
- Processes selected dialogue examples with two different approaches
- Generates summaries and displays them alongside human-written baselines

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
- `summarize_dialogue_without_prompt_engineering()`: Baseline summarization
- `summarize_zero_shot_inference_with_an_instruction_prompt()`: Prompted summarization

## Dependencies

- **torch** (2.5.1): PyTorch for model inference
- **datasets** (4.5.0): HuggingFace library for dataset management and caching
- **transformers** (4.38.2): HuggingFace library for pre-trained models

## Performance Comparison

**Without Prompt Engineering:**
- Model often generates next dialogue turns instead of summaries
- Less focused outputs
- Demonstrates the model's uncertainty about the task

**With Instruction Prompt:**
- Clearer understanding of the summarization task
- More concise and relevant summaries
- Better alignment with human baseline summaries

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

The original course material has been adapted, extended, and refactored with the following enhancements:
- Implementation of dataset caching mechanism for improved performance
- Refactored class architecture with property decorators (getters/setters)
- Comprehensive documentation and docstrings
- Enhanced project structure and error handling
- Additional technical details and usage examples

This adaptation serves as a platform for testing, debugging, and extending the knowledge presented in the course.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This project is for educational purposes, adapted from course materials by DeepLearning.AI.

## Contributing

Feel free to fork this project and experiment with:
- Different T5 model variants
- Other datasets from HuggingFace
- Custom prompt templates
- Fine-tuning approaches

