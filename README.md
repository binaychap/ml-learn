# openai-llm-agent

A small Python package scaffolded for OpenAI LLM experimentation.

## python version setup

```sh
source ~/.zshrc
pyenv local 3.11.4
poetry shell
Jupyter lab

```

## Development

Install dependencies:

```sh
poetry install
```

Run the package as a module:

```sh
poetry run python -m openai_llm_agent
```

Run the tests:

```sh
poetry run pytest
```

Run the python file:

```sh
poetry run python src/openai_llm_agent/ml.py

poetry run python src/openai_llm_agent/predict_price.py
```

Run in jupyter notebook

```sh
cd /Users/binayrai/github/ai/ml-learning
poetry shell
poetry run jupyter lab
poetry lock --no-update && poetry install
```
