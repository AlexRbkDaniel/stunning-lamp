from typing import Any
from pathlib import Path
import os

from datasets import load_dataset, load_from_disk
from transformers import AutoModelForSeq2SeqLM, T5ForConditionalGeneration
from transformers import AutoTokenizer


class Summarizer:
    """
    A class for summarizing dialogues using a pre-trained  model.

    This class encapsulates the functionality for loading a T5 model and tokenizer,
    managing a dataset of dialogue indices, and generating summaries without prompt engineering.

    Attributes:
        model (T5ForConditionalGeneration): The pre-trained  model for text generation.
        tokenizer (AutoTokenizer): The tokenizer for encoding and decoding text.
        dataset: The HuggingFace dataset containing dialogues and summaries.
        example_indices (list): A list of integer indices representing dialogue examples to summarize.
        dataset_cache_dir (str): Directory path where datasets are cached locally.
        dash_line (str): A separator line for formatting output.
    """
    model: T5ForConditionalGeneration
    tokenizer: AutoTokenizer
    dataset: Any
    example_indices: list
    dataset_cache_dir: str

    dash_line = '-'.join('' for x in range(100))

    def __init__(self, model_name: str):
        print("Loading pre-trained model {}".format(model_name))
        self.model: T5ForConditionalGeneration = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("Model loaded successfully.")
        print("Loading tokenizer for model {}".format(model_name))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        print("Tokenizer loaded successfully.")
        self.__model_name = model_name
        self._dataset = None
        self._example_indices = []

        # Create cache directory for datasets
        self.dataset_cache_dir = os.path.join(os.path.dirname(__file__), 'cached_datasets')
        Path(self.dataset_cache_dir).mkdir(parents=True, exist_ok=True)

    @property
    def dataset(self):
        return self._dataset

    @dataset.setter
    def dataset(self, data_set) -> None:
        # Create a safe filename from the dataset name
        dataset_name_safe = data_set.replace('/', '_')
        cache_path = os.path.join(self.dataset_cache_dir, dataset_name_safe)

        # Check if cached dataset exists and is not empty
        if os.path.exists(cache_path) and os.listdir(cache_path):
            print(f"Loading dataset from cache: {cache_path}")
            self._dataset = load_from_disk(cache_path)
            print("Dataset loaded successfully from cache.")
        else:
            print(f"Cache not found. Downloading dataset: {data_set}")
            self._dataset = load_dataset(data_set)
            print("Dataset downloaded successfully.")
            print(f"Saving dataset to cache: {cache_path}")
            self._dataset.save_to_disk(cache_path)
            print("Dataset saved to cache successfully.")

    @property
    def example_indices(self) -> list:
        return self._example_indices

    @example_indices.setter
    def example_indices(self, indices: list) -> None:
        self._example_indices = indices

    @property
    def model_name(self) -> str:
        return self.__model_name

    def summarize_dialogue_without_prompt_engineering(self) -> None:
        """
        Generate and display summaries for dialogues without any prompt engineering.

        This method processes each dialogue in the example_indices by directly feeding the raw
        dialogue text to the T5 model without any additional instructions or prompt formatting.
        It demonstrates the baseline performance of the model on summarization tasks.

        For each example, the method:
        - Retrieves the dialogue and baseline human summary from the test dataset
        - Encodes the dialogue using the tokenizer
        - Generates a summary using the T5 model (max 50 new tokens)
        - Displays the input dialogue, baseline human summary, and model-generated summary

        Returns:
            None
        """
        for i, index in enumerate(self.example_indices):
            dialogue = self.dataset['test'][index]['dialogue']
            summary = self.dataset['test'][index]['summary']

            print(self.dash_line)
            print('Example ', i + 1)
            print(self.dash_line)
            print(f'INPUT PROMPT:\n{dialogue}')
            print(self.dash_line)
            print(f'BASELINE HUMAN SUMMARY:\n{summary}')
            print(self.dash_line)

            inputs = self.tokenizer(dialogue, return_tensors='pt')
            output = self.tokenizer.decode(
                self.model.generate(
                    inputs["input_ids"],
                    max_new_tokens=50,
                )[0],
                skip_special_tokens=True
            )

            print(f'MODEL GENERATION - WITHOUT PROMPT ENGINEERING:\n{output}\n')

    def summarize_zero_shot_inference_with_an_instruction_prompt(self, custom_prompt: str = None) -> None:
        """
        Generate and display summaries using zero-shot inference with instruction prompts.

        This method enhances the model's summarization performance by wrapping each dialogue
        in an instruction prompt that explicitly asks the model to summarize the conversation.
        This technique, known as zero-shot prompting, provides task-specific context to guide
        the model's generation without requiring fine-tuning.

        Args:
            custom_prompt (str, optional): A custom instruction to use instead of the default
                "Summarize the following conversation." If not provided, the default prompt is used.

        For each example, the method:
        - Constructs an instruction prompt with the format:
          "{instruction}\n\n{dialogue}\n\nSummary:"
        - Retrieves the baseline human summary from the test dataset
        - Encodes the constructed prompt using the tokenizer
        - Generates a summary using the T5 model (max 50 new tokens)
        - Displays the input prompt, baseline human summary, and model-generated summary

        Returns:
            None
        """
        default_prompt: str = "Summarize the following conversation."
        instruction = custom_prompt if custom_prompt is not None else default_prompt

        for i, index in enumerate(self.example_indices):
            dialogue = self.dataset['test'][index]['dialogue']
            summary = self.dataset['test'][index]['summary']

            prompt = f"""
{instruction}

{dialogue}

Summary:
"""

            print(self.dash_line)
            print('Example ', i + 1)
            print(self.dash_line)
            print(f'INPUT PROMPT:\n{prompt}')
            print(self.dash_line)
            print(f'BASELINE HUMAN SUMMARY:\n{summary}')
            print(self.dash_line)

            # Input constructed prompt instead of the dialogue.
            inputs = self.tokenizer(prompt, return_tensors='pt')
            output = self.tokenizer.decode(
                self.model.generate(
                    inputs["input_ids"],
                    max_new_tokens=50,
                )[0],
                skip_special_tokens=True
            )

            print(f'MODEL GENERATION - ZERO SHOT:\n{output}\n')
