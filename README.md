# Intent routing for a bank chatbot: small models and LLMs side by side

[![CI](https://github.com/Ashhar-Hussain/intent-routing-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhar-Hussain/intent-routing-llm/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/intent-routing-llm/blob/main/notebooks/gpu_llm_routing.ipynb)

A support chatbot first has to decide what a customer wants: a lost card, a pending transfer, a refund. This project asks which model should make that decision, and what it costs. It compares cheap classifiers, a fine-tuned encoder, QLoRA-tuned Qwen models and a prompted Qwen-7B on the same split of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (77 intents, 9,002 training, 1,001 validation and 3,080 test messages), on clean messages and on the same messages with keyboard typos, and it tests a cascade that sends only uncertain messages to the expensive model.

## Main findings

1. **On clean messages, five approaches are tied at 93.1-93.7% accuracy**: BGE-small embeddings with logistic regression, fine-tuned ModernBERT-base, QLoRA-tuned Qwen2.5-1.5B and Qwen2.5-7B, and Qwen2.5-7B prompted with 8 retrieved examples. None differs significantly from the best model by McNemar's test (all p > 0.13).
2. **The prompt matters more than the model size.** Qwen2.5-7B given only the 77 intent names reaches 63.4%. Showing it the 8 most similar training messages lifts it to 93.3% (+29.9 points). Most zero-shot errors confuse close intents such as `card_arrival` and `card_delivery_estimate`.
3. **Typos separate the models.** The encoders lose about 5 points (BGE 93.1 to 88.1, ModernBERT 93.7 to 88.3). The LLM-based classifiers lose only 0.9-1.8 points (Qwen2.5-1.5B QLoRA 91.7, Qwen2.5-7B QLoRA 92.0, Qwen2.5-7B with retrieved examples 92.4).
4. **Routing beats either model alone when text is noisy.** ModernBERT answers when it is confident and sends the least confident 25% of messages to Qwen2.5-7B with retrieved examples: 93.1% on the typo set, above ModernBERT alone (88.3%) and the LLM alone (92.4%), while three quarters of the messages never reach the LLM. On clean text, sending only 5% gives 94.4% (ModernBERT alone: 93.7%).
5. **Cost.** ModernBERT needs 0.12 ms per message on the GPU; Qwen2.5-7B with 8 examples needs 29 ms, about 250 times more. Routing only the uncertain messages keeps most of the speed.

![Cascade accuracy on messages with typos](assets/cascade_typos.png)

## All results

Test set, 95% bootstrap intervals over messages. Typos: one random keyboard edit (swap, drop, double or neighbouring key) in 15% of the words longer than three letters ([`add_typos`](src/common.py)). Raw numbers and cascade curves: [`results/gpu_results.json`](results/gpu_results.json) and [`results/baselines.json`](results/baselines.json).

| Model | Test accuracy | Macro-F1 | Accuracy with typos | Time per message | Training time |
|---|---|---|---|---|---|
| TF-IDF (word 1-2 + character 2-5 grams) + logistic regression | 0.911 (0.901-0.921) | 0.911 | 0.894 | 0.08 ms (CPU) | 21 s (CPU) |
| BGE-small embeddings + logistic regression | 0.931 (0.922-0.940) | 0.931 | 0.881 | 0.07 ms | 20 s |
| ModernBERT-base, fully fine-tuned (5 epochs) | **0.937** (0.928-0.946) | 0.937 | 0.883 | 0.12 ms | 44 s |
| Qwen2.5-1.5B-Instruct, QLoRA + classification head (2 epochs) | 0.934 (0.925-0.943) | 0.934 | 0.917 | 1.6 ms | 219 s |
| Qwen2.5-7B-Instruct, QLoRA + classification head (2 epochs) | 0.934 (0.925-0.942) | 0.934 | 0.920 | 3.9 ms | 249 s |
| Qwen2.5-7B-Instruct, zero-shot (77 intent names in the prompt) | 0.634 (0.618-0.650) | 0.598 | not run | 20 ms | none |
| Qwen2.5-7B-Instruct, 8 retrieved examples in the prompt | 0.933 (0.924-0.942) | 0.933 | **0.924** | 29 ms | none |

Times are batch throughput on one NVIDIA RTX PRO 6000 (Blackwell, 96 GB) in Colab Pro, unless marked CPU. Answers of the prompted model that were not an exact intent name: 2.9% zero-shot, 0.06% with examples; they were mapped to the closest name.

**Most frequent errors of the best clean-text model (ModernBERT):** `declined_transfer` read as `declined_card_payment` (6 times), `pending_transfer` as `balance_not_updated_after_bank_transfer` (6), `balance_not_updated_after_bank_transfer` as `transfer_timing` (4). These intents overlap in meaning, so a production router should confirm them with the customer rather than guess.

## Method

- **Split:** 10% of the official training set held out (stratified) for validation; the official test set used once. Same split, typo function and metrics in the CPU script and the GPU notebook (shared [`src/common.py`](src/common.py)).
- **ModernBERT:** full fine-tuning, learning rate 5e-5, batch 32, 5 epochs.
- **QLoRA:** 4-bit NF4 base model with double quantization, LoRA rank 16 (alpha 32, dropout 0.05) on all attention and MLP projections, trainable classification head, paged 8-bit AdamW, learning rate 2e-4 (1.5B) or 1e-4 (7B), 2 epochs.
- **Prompting:** greedy decoding; system prompt asks for one intent name; the few-shot prompt adds the 8 training messages with the highest BGE cosine similarity, most similar last.
- **Cascade:** messages sorted by the cheap model's top probability; the least confident share goes to the stronger model.
- **Tracking:** every run logged to MLflow (SQLite backend).

**Limitations:** one seed per fine-tuned model; the typos are synthetic; Banking77 is English only; the times are batch throughput, not single-request latency.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.baselines        # CPU baselines, logged to MLflow (mlflow.db) and results/baselines.json
mlflow ui --backend-store-uri sqlite:///mlflow.db
python scripts/plot_cascade.py # redraws assets/cascade_typos.png from results/gpu_results.json
```

GPU part: open the notebook with the Colab badge above, choose a GPU runtime and run all cells. It clones this repository, so the split, the typo function and the metrics are the same code as the CPU baselines. With less than 39 GB of GPU memory, the 7B QLoRA run is skipped.

## Layout

- `src/common.py`: data split, typo generator, bootstrap metrics, mapping of LLM answers to intent names
- `src/baselines.py`: CPU baselines with MLflow logging
- `notebooks/gpu_llm_routing.ipynb`: GPU models, cascades and McNemar tests
- `scripts/plot_cascade.py`: the figure above
- `tests/`: unit tests (run in CI with ruff)

## Related studies

- [urdu-quant-fidelity](https://github.com/Ashhar-Hussain/urdu-quant-fidelity): whether 8-bit and 4-bit LLMs stay faithful in Urdu
- [ami-edge-shift](https://github.com/Ashhar-Hussain/ami-edge-shift): whether INT8 compression hurts insect classifiers most in new regions
- [docs-qa-rag-api](https://github.com/Ashhar-Hussain/docs-qa-rag-api): question answering over your own documents, with cited sources

## License

MIT
