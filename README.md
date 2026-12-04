# Intent routing for a bank chatbot: small models and LLMs side by side

[![CI](https://github.com/Ashhar-Hussain/intent-routing-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhar-Hussain/intent-routing-llm/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/intent-routing-llm/blob/main/notebooks/gpu_llm_routing.ipynb)

A support chatbot first has to decide what a customer wants: a lost card, a pending transfer, a refund. This project asks which model should make that decision, and what it costs. It compares cheap classifiers, a fine-tuned encoder, QLoRA-tuned Qwen models and prompted Qwen-7B on the same split of [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (77 intents, 10,003 training and 3,080 test messages), on clean messages and on the same messages with keyboard typos, and it tests a cascade that sends only uncertain messages to the expensive model.

## Results so far (CPU baselines)

Test set, 95% bootstrap intervals over messages. Typos: one random keyboard edit in 15% of the words longer than three letters ([`add_typos`](src/common.py)).

| Model | Test accuracy | Macro-F1 | Accuracy with typos | Time per message (CPU) |
|---|---|---|---|---|
| TF-IDF (word 1-2 + character 2-5 grams) + logistic regression | 0.911 (0.901-0.921) | 0.911 | 0.894 | 0.08 ms |
| BGE-small embeddings + logistic regression | 0.931 (0.922-0.940) | 0.931 | 0.880 | 38 ms |

The embedding model is more accurate on clean text but loses more under typos (5.1 points against 1.6), because character n-grams still match a word with one wrong letter. Raw numbers: [`results/baselines.json`](results/baselines.json).

The GPU comparison (ModernBERT, QLoRA Qwen2.5-1.5B and 7B, prompted Qwen2.5-7B zero-shot and with 8 retrieved examples, cascades and McNemar tests) runs in the [Colab notebook](notebooks/gpu_llm_routing.ipynb).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.baselines        # CPU baselines, logged to MLflow (mlflow.db) and results/baselines.json
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

GPU part: open the notebook in Colab with the badge above, choose an A100 (or L4) runtime and run all cells. It clones this repository, so the data split, the typo function and the metrics are the same code as the CPU baselines.

## Layout

- `src/common.py`: data split (10% stratified validation), typo generator, bootstrap metrics, mapping of LLM answers to intent names
- `src/baselines.py`: CPU baselines with MLflow logging
- `notebooks/gpu_llm_routing.ipynb`: GPU models, cascades and significance tests
- `tests/`: unit tests (run in CI with ruff)

## License

MIT
