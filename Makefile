# ==============================================================================
# BluaDiagnostics — Makefile
# ==============================================================================

.PHONY: install run eval rag-rebuild clean help

help:  ## Mostra esta ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Instala dependências
	pip install -r requirements.txt

run:  ## Inicia interface Streamlit
	streamlit run app/main.py

eval:  ## Executa suite de evals e salva em evals/sprint2_results.json
	python evals/runner.py

rag-rebuild:  ## Força rebuild do vector store Chroma
	python -c "from src.rag.knowledge_base import build_vector_store; build_vector_store(force_rebuild=True)"

clean:  ## Remove vector store e cache Python
	rm -rf data/chroma_db/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
