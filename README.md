# Fine-Tuning Llama 2 on Medical Terms with QLoRA

Supervised fine-tuning of a 7-billion-parameter Llama 2 model on 6,861 explanations of medical terms. The model is loaded in 4-bit precision and trained through small LoRA adapters (the QLoRA approach), using Hugging Face Transformers, PEFT, TRL and bitsandbytes. The whole run fits on one Colab GPU and took 44 minutes.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/llama2-medical-qlora/blob/main/llama2_medical_finetune.ipynb)

## Results

| Setting | Value |
|---|---|
| Starting model | [`aboonaji/llama2finetune-v2`](https://huggingface.co/aboonaji/llama2finetune-v2): Llama 2 7B with a LoRA adapter, loaded in 4-bit |
| Dataset | [`aboonaji/wiki_medical_terms_llam2_format`](https://huggingface.co/datasets/aboonaji/wiki_medical_terms_llam2_format): 6,861 examples in Llama 2's `[INST]` prompt format |
| Training | 1,000 steps at batch size 8 (8,000 examples, 1.17 epochs) |
| Training time | 44 min on a Colab A100 (3.0 examples per second) |
| Training loss | 1.312 at step 500, 1.235 at step 1,000 (average 1.273) |

### Example answer

Prompt: *How can I know if i am prediabetic*

The fine-tuned model answers in an encyclopedic style: it defines prediabetes, says the condition raises the risk of type 2 diabetes and can often be reversed with lifestyle changes, lists risk factors (weight, inactivity, family history, age over 45, gestational diabetes, high blood pressure and cholesterol), and starts a section on symptoms. The answer is cut off mid-word because generation was capped at 300 tokens, counting the prompt. The full output is in the notebook.

This is a demonstration, not a medical tool. Nobody has checked the answers for accuracy, and they shouldn't be used as medical advice.

## How it works

1. **4-bit loading:** bitsandbytes stores the weights in 4-bit NF4 format and computes in float16. That cuts the weights from about 13.5 GB to roughly a quarter of that, so the 7B model fits on a single GPU.
2. **LoRA adapters:** the original weights stay frozen. PEFT adds small trainable low-rank matrices (rank 64, alpha 16, dropout 0.1) to the model's attention layers, so only a tiny fraction of the parameters is trained.
3. **Supervised fine-tuning:** TRL's `SFTTrainer` trains on the dataset's `text` field (sequences up to 1,024 tokens) with next-token prediction loss.
4. **Tokenizer:** the end-of-sequence token is reused for padding, with padding on the right.
5. **Chatting:** a Transformers `text-generation` pipeline wraps the prompt in Llama 2's `<s>[INST] ... [/INST]` format.

| Hyperparameter | Value |
|---|---|
| Quantization | 4-bit NF4, float16 compute |
| LoRA rank / alpha / dropout | 64 / 16 / 0.1 |
| Batch size | 8 |
| Training steps | 1,000 |
| Learning rate | 5e-5 (Transformers default) |
| Max sequence length | 1,024 tokens (TRL default) |

## Run it

Use the Colab badge above with a GPU runtime. This run used an A100; on a GPU with less memory, lower `per_device_train_batch_size`.

- The notebook pins `transformers==4.46.3`, `peft==0.13.2` and `trl==0.12.0`. Newer TRL versions moved some `SFTTrainer` arguments into `SFTConfig`, so the notebook won't run unchanged on them.
- Training logs to Weights & Biases and asks for an API key when it starts. To skip that, add `report_to="none"` to `TrainingArguments`.

## Files

- `llama2_medical_finetune.ipynb`: the full pipeline (installs, 4-bit model loading, tokenizer, LoRA and trainer setup, training, chatting with the model)

## What I learned

- How 4-bit quantization and LoRA together make it possible to fine-tune a 7B model on one GPU.
- How the Hugging Face stack fits together: Transformers loads the model, bitsandbytes quantizes it, PEFT adds the adapters, and TRL runs the training.
- How much library versions matter: the pinned versions were needed because the APIs changed.

## Next steps

1. **Evaluate it.** Hold out a test split, report validation loss, and compare answers from the model before and after fine-tuning on the same questions.
2. **Log more often.** The default logging interval only recorded loss twice. `logging_steps=25` and an evaluation set would give a real learning curve.
3. **Save the adapter.** The trained adapter only existed in the Colab session. `trainer.save_model()` or `push_to_hub()` would keep it.
4. **Check the adapters.** The starting checkpoint already contains a LoRA adapter, so it's worth printing `model.print_trainable_parameters()` to confirm what was actually trained.
5. **Generate better answers.** Use `max_new_tokens` instead of `max_length` so the prompt doesn't count against the answer, and use the tokenizer's chat template.
6. **Update the code.** Move the deprecated `SFTTrainer` arguments into `SFTConfig` so it runs on current TRL.

## Notes

- This is not 100% my own code I learned this from "AI A-Z [2026]: Agentic AI, Gen AI, Prompt Engineering and RL" By Hadelin De Ponteves and Krill Eremenko located on Udemy.
- Llama 2 is released under Meta's Llama 2 Community License.
