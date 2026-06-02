import torch
from tqdm import tqdm
from dataclasses import dataclass
from datasets import load_dataset
from transformers import AutoTokenizer, BartConfig, pipeline
from trl import PPOConfig, PPOTrainer

# Define the configuration for PPO Trainer
@dataclass
class Args(PPOConfig):
    model_name: str = "gpt2"  # Base model to be fine-tuned
    learning_rate: float = 1.41e-5
    batch_size: int = 128
    ppo_epochs: int = 4
    max_grad_norm: float = 1.0
    cliprange: float = 0.2
    vf_coef: float = 0.1
    optimizer_type: str = "adam"
    target_kl: float = 0.01
    use_score_scaling: bool = False
    use_score_norm: bool = False

def main():
    # Initialize configuration
    args = Args()

    # Load pretrained model and tokenizer
    model = BartConfig.from_pretrained(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Load reward model
    reward_model = pipeline("text-classification", model="lvwerra/distilbert-imdb")

    # Prepare dataset
    dataset = load_dataset("HuggingFaceH4/cherry_picked_prompts", split="train")
    dataset = dataset.rename_column("prompt", "query")
    dataset = dataset.remove_columns(["meta", "completion"])

    def tokenize(sample):
        sample["input_ids"] = tokenizer.encode(sample["query"])
        return sample

    dataset = dataset.map(tokenize, batched=False)

    # Initialize PPOTrainer
    ppo_trainer = PPOTrainer(
        model=model,
        config=args,
        dataset=dataset,
        tokenizer=tokenizer,
    )

    # Training loop
    epochs = 10
    for epoch in tqdm(range(epochs), desc="Epoch"):
        for batch in tqdm(ppo_trainer.dataloader, desc="Batch"):
            query_tensors = batch["input_ids"]

            # Generate responses from the model
            response_tensors = ppo_trainer.generate(query_tensors)

            # Compute rewards using the reward model
            texts = [q + r for q, r in zip(batch["query"], batch["response"])]
            pipe_outputs = reward_model(texts)
            rewards = [torch.tensor(output[1]["score"]) for output in pipe_outputs]

            # Perform PPO step with generated responses and rewards
            stats = ppo_trainer.step(query_tensors, response_tensors, rewards)

            # Log training statistics
            ppo_trainer.log_stats(stats, batch, rewards)

    # Save trained model
    ppo_trainer.save_pretrained("my_ppo_model")

if __name__ == "__main__":
    main()
