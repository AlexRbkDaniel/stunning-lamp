import warnings

from summarizer import Summarizer

warnings.filterwarnings("ignore")

huggingface_dataset_name = "knkarthick/dialogsum"
model_name = "google/flan-t5-base"
example_indices = [40, 200]

summarizer = Summarizer(model_name)

summarizer.dataset = huggingface_dataset_name
summarizer.example_indices = example_indices

# First approach: Summarize dialogue without prompt engineering
print("Summarizing dialogue without prompt engineering:")
print("START")
summarizer.summarize_dialogue_without_prompt_engineering()
print("END")
# You can see that the guesses of the model make some sense, but it doesn't seem to be sure what task it is supposed to accomplish.
# Seems it just makes up the next sentence in the dialogue.
# Prompt engineering can help here.

# Second approach: Summarize dialogue with an instruction prompt
# Zero-shot inference with an instruction prompt is a powerful technique that can significantly improve the performance of language models on specific tasks.
# By providing a clear and concise instruction, we can guide the model to generate more relevant and accurate summaries.
# This approach leverages the model's ability to understand and follow instructions, even without any fine-tuning on the specific task.
print("Summarizing dialogue with an instruction prompt:")
print("Zero Shot Inference with an Instruction Prompt:")
print("START")
summarizer.summarize_zero_shot_inference_with_an_instruction_prompt()
# The instruction prompt provides the model with a clear task definition, which helps it to focus on generating a summary rather than just continuing the dialogue.
# Try different prompts and see how it affects the model's performance!
custom_prompt = input("Enter a custom instruction prompt for summarization (or press Enter to use the default prompt): ")
if custom_prompt.strip() == "":
    custom_prompt = None
summarizer.summarize_zero_shot_inference_with_an_instruction_prompt(custom_prompt=custom_prompt)
print("END")

# Third approach: One-shot inference
# One-shot inference provides the model with ONE example of the expected output format
# before asking it to generate a summary. This helps the model understand the task better
# by showing it what kind of output is expected with a single demonstration.
print("\n" + "="*100)
print("One Shot Inference (1 demonstration example):")
print("="*100)
print("START")

# Use example index 40 as the single demonstration example (dialogue + summary)
# and summarize example index 200
example_indices_full = [40]  # Single full example to learn from
summarizer.summarize_one_shot_inference(
    example_indices_full=example_indices_full,
    example_indices_to_summarize=[200]  # Example to summarize
)
print("END")

# Fourth approach: Few-shot inference
# Few-shot inference provides the model with MULTIPLE examples (typically 2-5)
# of the expected output format. This generally produces better results than one-shot
# because the model can learn patterns from multiple demonstrations.
print("\n" + "="*100)
print("Few-Shot Inference (multiple demonstration examples):")
print("="*100)
print("START")

# Example 1: Using 2 demonstration examples
print("\n--- Few-Shot with 2 examples ---")
example_indices_full_2 = [40, 80]  # Two full examples
summarizer.summarize_few_shot_inference(
    example_indices_full=example_indices_full_2,
    example_indices_to_summarize=[200]
)

# Example 2: Using 3 demonstration examples (typically better quality)
print("\n--- Few-Shot with 3 examples ---")
example_indices_full_3 = [40, 80, 120]  # Three full examples
summarizer.summarize_few_shot_inference(
    example_indices_full=example_indices_full_3,
    example_indices_to_summarize=[200]
)

# Example 3: Few-shot with multiple dialogues to summarize
print("\n--- Few-Shot: summarizing multiple dialogues ---")
summarizer.summarize_few_shot_inference(
    example_indices_full=[40, 80],  # Two demonstration examples
    example_indices_to_summarize=[200, 250, 300]  # Summarize 3 different dialogues
)

print("END")

