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
print("END")
# The instruction prompt provides the model with a clear task definition, which helps it to focus on generating a summary rather than just continuing the dialogue.
# Try different prompts and see how it affects the model's performance!
custom_prompt = input("Enter a custom instruction prompt for summarization (or press Enter to use the default prompt): ")
if custom_prompt.strip() == "":
    custom_prompt = None
summarizer.summarize_zero_shot_inference_with_an_instruction_prompt(custom_prompt=custom_prompt)
