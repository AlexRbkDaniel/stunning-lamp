from typing import Any, Callable, Optional
from pathlib import Path
import os

from datasets import load_dataset, load_from_disk
from transformers import AutoModelForSeq2SeqLM, T5ForConditionalGeneration
from transformers import AutoTokenizer


class Summarizer:
    """
    A class for summarizing dialogues using a pre-trained  model.

    This class encapsulates the functionality for loading a T5 model and tokenizer,
    managing a dataset of dialogue indices, and generating summaries with various prompting strategies.

    Attributes:
        model (T5ForConditionalGeneration): The pre-trained  model for text generation.
        tokenizer (AutoTokenizer): The tokenizer for encoding and decoding text.
        dataset: The HuggingFace dataset containing dialogues and summaries.
        example_indices (list): A list of integer indices representing dialogue examples to summarize.
        dataset_cache_dir (str): Directory path where datasets are cached locally.
        dash_line (str): A separator line for formatting output.
        max_new_tokens (int): Maximum number of new tokens to generate.
    """
    model: T5ForConditionalGeneration
    tokenizer: AutoTokenizer
    dataset: Any
    example_indices: list
    dataset_cache_dir: str
    max_new_tokens: int

    dash_line = '-'.join('' for x in range(100))

    def __init__(self, model_name: str, max_new_tokens: int = 50):
        """
        Initialize the Summarizer with a pre-trained model.

        Args:
            model_name (str): Name of the pre-trained model to load.
            max_new_tokens (int): Maximum number of new tokens to generate. Defaults to 50.
        """
        print("Loading pre-trained model {}".format(model_name))
        self.model: T5ForConditionalGeneration = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        print("Model loaded successfully.")
        print("Loading tokenizer for model {}".format(model_name))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        print("Tokenizer loaded successfully.")
        self.__model_name = model_name
        self._dataset = None
        self._example_indices = []
        self.max_new_tokens = max_new_tokens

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

    def _generate_summary(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        """
        Generate a summary for the given prompt using the model.

        Args:
            prompt (str): The input prompt to generate a summary for.
            max_new_tokens (Optional[int]): Maximum number of new tokens to generate.
                If None, uses the instance's max_new_tokens attribute.

        Returns:
            str: The generated summary text.
        """
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        inputs = self.tokenizer(prompt, return_tensors='pt')
        output = self.tokenizer.decode(
            self.model.generate(
                inputs["input_ids"],
                max_new_tokens=max_new_tokens,
            )[0],
            skip_special_tokens=True
        )
        return output

    def _display_results(self, example_num: int, prompt: str, baseline_summary: str,
                        model_output: str, method_label: str) -> None:
        """
        Display the results of a summarization attempt in a formatted manner.

        Args:
            example_num (int): The example number (1-based).
            prompt (str): The input prompt that was used.
            baseline_summary (str): The baseline human summary.
            model_output (str): The model-generated summary.
            method_label (str): Label describing the summarization method used.
        """
        print(self.dash_line)
        print('Example ', example_num)
        print(self.dash_line)
        print(f'INPUT PROMPT:\n{prompt}')
        print(self.dash_line)
        print(f'BASELINE HUMAN SUMMARY:\n{baseline_summary}')
        print(self.dash_line)
        print(f'MODEL GENERATION - {method_label}:\n{model_output}\n')

    def _get_example_data(self, index: int, split: str = 'test') -> tuple[str, str]:
        """
        Retrieve dialogue and summary data for a given index from the dataset.

        Args:
            index (int): The index of the example in the dataset.
            split (str): The dataset split to use (default: 'test').

        Returns:
            tuple[str, str]: A tuple containing (dialogue, summary).
        """
        dialogue = self.dataset[split][index]['dialogue']
        summary = self.dataset[split][index]['summary']
        return dialogue, summary

    def _process_examples_with_strategy(self, prompt_builder: Callable[[str], str],
                                       method_label: str, max_new_tokens: Optional[int] = None) -> None:
        """
        Process all example indices using a given prompt building strategy.

        This is a generic method that encapsulates the common pattern of:
        1. Iterating through example indices
        2. Building a prompt using the provided strategy
        3. Generating a summary
        4. Displaying results

        Args:
            prompt_builder (Callable[[str], str]): A function that takes a dialogue and returns a prompt.
            method_label (str): Label describing the summarization method used.
            max_new_tokens (Optional[int]): Maximum number of new tokens to generate.
                If None, uses the instance's max_new_tokens attribute.
        """
        for i, index in enumerate(self.example_indices):
            dialogue, baseline_summary = self._get_example_data(index)
            prompt = prompt_builder(dialogue)
            model_output = self._generate_summary(prompt, max_new_tokens)
            self._display_results(i + 1, prompt, baseline_summary, model_output, method_label)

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
        # Identity function: returns the dialogue as-is without modification
        prompt_builder = lambda dialogue: dialogue
        self._process_examples_with_strategy(prompt_builder, "WITHOUT PROMPT ENGINEERING")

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

        # Build prompt with instruction
        def prompt_builder(dialogue: str) -> str:
            return f"""
{instruction}

{dialogue}

Summary:
"""

        self._process_examples_with_strategy(prompt_builder, "ZERO SHOT")

    def summarize_zero_shot_interference_with_template_prompt(self) -> None:
        """
        Generate and display summaries using zero-shot inference with a template prompt.

        This method uses a conversational question format to guide the model.
        The template wraps the dialogue with "Dialogue:" and "What was going on?"
        to prompt the model for a summary in a more natural way.

        Returns:
            None
        """
        # Build prompt with template format
        def prompt_builder(dialogue: str) -> str:
            return f"""
Dialogue:

{dialogue}

What was going on?
"""

        self._process_examples_with_strategy(prompt_builder, "ZERO SHOT")

    def _make_one_shot_prompt(self, example_indices_full: list[int], dialogue_to_summarize: str,
                             split: str = 'test') -> str:
        """
        Build a one-shot prompt with full examples followed by the dialogue to summarize.

        Args:
            example_indices_full (list[int]): List of indices for full examples (dialogue + summary).
            dialogue_to_summarize (str): The dialogue that needs to be summarized.
            split (str): The dataset split to use for examples (default: 'test').

        Returns:
            str: The constructed one-shot prompt.
        """
        prompt = ''

        # Add full examples (dialogue + summary)
        for index in example_indices_full:
            dialogue, summary = self._get_example_data(index, split)

            # The stop sequence '{summary}\n\n\n' is important for FLAN-T5
            prompt += f"""
Dialogue:

{dialogue}

What was going on?
{summary}


"""

        # Add the dialogue to summarize (without the summary)
        prompt += f"""
Dialogue:

{dialogue_to_summarize}

What was going on?
"""

        return prompt

    def summarize_one_shot_inference(self, example_indices_full: list[int],
                                    example_indices_to_summarize: Optional[list[int]] = None,
                                    split: str = 'test') -> None:
        """
        Generate and display summaries using one-shot inference.

        This method provides the model with ONE complete example (dialogue + summary)
        before asking it to summarize new dialogues. This technique helps the model
        understand the expected output format and style by showing a single example.

        Args:
            example_indices_full (list[int]): Index(es) of example to use as demonstration
                (dialogue + summary pair that the model will learn from).
                For true one-shot, use a single-element list, e.g., [40].
            example_indices_to_summarize (Optional[list[int]]): Indices of examples to summarize.
                If None, uses the instance's example_indices attribute.
            split (str): The dataset split to use (default: 'test').

        Returns:
            None

        Example:
            >>> summarizer.summarize_one_shot_inference(
            ...     example_indices_full=[40],
            ...     example_indices_to_summarize=[200]
            ... )
        """
        if example_indices_to_summarize is None:
            example_indices_to_summarize = self.example_indices

        # Determine the label based on number of examples
        num_examples = len(example_indices_full)
        if num_examples == 1:
            method_label = "ONE SHOT"
        else:
            method_label = f"FEW SHOT ({num_examples} examples)"

        for i, index in enumerate(example_indices_to_summarize):
            dialogue, baseline_summary = self._get_example_data(index, split)

            # Build prompt with examples
            prompt = self._make_one_shot_prompt(example_indices_full, dialogue, split)

            # Generate summary
            model_output = self._generate_summary(prompt)

            # Display results
            self._display_results(i + 1, prompt, baseline_summary, model_output, method_label)

    def summarize_few_shot_inference(self, example_indices_full: list[int],
                                    example_indices_to_summarize: Optional[list[int]] = None,
                                    split: str = 'test') -> None:
        """
        Generate and display summaries using few-shot inference.

        This method provides the model with MULTIPLE complete examples (dialogue + summary pairs)
        before asking it to summarize new dialogues. This technique, known as few-shot learning,
        helps the model better understand the expected output format, style, and quality by
        showing multiple demonstrations. Generally performs better than one-shot as the model
        can learn from more examples.

        Args:
            example_indices_full (list[int]): Indices of examples to use as full demonstrations
                (dialogue + summary pairs that the model will learn from).
                Typically 2-5 examples work well. More examples = better quality but longer prompts.
            example_indices_to_summarize (Optional[list[int]]): Indices of examples to summarize.
                If None, uses the instance's example_indices attribute.
            split (str): The dataset split to use (default: 'test').

        Returns:
            None

        Example:
            >>> # Use 3 demonstration examples
            >>> summarizer.summarize_few_shot_inference(
            ...     example_indices_full=[40, 80, 120],
            ...     example_indices_to_summarize=[200]
            ... )
        """
        if example_indices_to_summarize is None:
            example_indices_to_summarize = self.example_indices

        num_examples = len(example_indices_full)
        method_label = f"FEW SHOT ({num_examples} examples)"

        for i, index in enumerate(example_indices_to_summarize):
            dialogue, baseline_summary = self._get_example_data(index, split)

            # Build few-shot prompt with multiple examples
            prompt = self._make_one_shot_prompt(example_indices_full, dialogue, split)

            # Generate summary
            model_output = self._generate_summary(prompt)

            # Display results
            self._display_results(i + 1, prompt, baseline_summary, model_output, method_label)

