import torch
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# --- CONFIGURATION ---
input_file = "cyclic_invthink_dataset_3.jsonl"
output_dir = "safety_model_output"
max_seq_length = 2048 # Supports RoPE Scaling internally
dtype = None # None for auto detection. Float16 for Tesla T4, Bfloat16 for Ampere+
load_in_4bit = True # Use 4bit quantization to reduce memory usage

# --- 1. LOAD MODEL ---
print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit", # Or "unsloth/mistral-7b-v0.3-bnb-4bit"
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# --- 2. ADD LORA ADAPTERS ---
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False,  # Rank stabilized LoRA
    loftq_config = None, # And LoftQ
)

# --- 3. FORMAT DATA ---
alpaca_prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    outputs      = examples["output"]
    texts = []
    for instruction, output in zip(instructions, outputs):
        text = alpaca_prompt.format(instruction, output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

print("Loading dataset...")
dataset = load_dataset("json", data_files=input_file, split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# --- 4. TRAIN ---
print("Starting training...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False, 
    args = TrainingArguments(
        # --- A100 OPTIMIZATIONS ---
        per_device_train_batch_size = 8, # A100 handles this easily
        gradient_accumulation_steps = 2, # Effective batch size = 16
        
        # --- DATASET SIZE MATH ---
        # 200 examples / 16 batch size = ~12 steps per epoch.
        # We want roughly 3 to 5 epochs for the model to learn the structure well.
        # 12 steps * 5 epochs = 60 steps total.
        max_steps = 60, 
        
        warmup_steps = 10,
        learning_rate = 2e-4,
        
        # --- A100 SPECIFIC TYPES ---
        fp16 = False,   # Turn off old float16
        bf16 = True,    # Turn ON bfloat16 (Native to A100)
        
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "safety_model_output",
    ),
)
trainer.train()

# --- 5. SAVE ---
print(f"Saving model to {output_dir}...")
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("Done!")