"""Azure OpenAI clients. The ONLY paid component of the project.

Used for (a) generating answers for the RAGAS sample and (b) the RAGAS judge.
Embeddings for RETRIEVAL stay local (see index.py); the Azure embedding
deployment here is only for RAGAS-internal metrics (e.g. answer relevancy).

Keys come from .env (see .env.example). Never hard-code them.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing env var {name} — copy .env.example to .env and fill it in.")
    return val


def generator_client():
    """Raw Azure OpenAI client for answer generation. Returns (client, deployment)."""
    from openai import AzureOpenAI

    client = AzureOpenAI(
        azure_endpoint=_require("AZURE_OPENAI_ENDPOINT"),
        api_key=_require("AZURE_OPENAI_API_KEY"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    )
    return client, _require("AZURE_GENERATOR_DEPLOYMENT")


def generate_answer(query: str, contexts: list[str]) -> str:
    """Single grounded answer. Keep the prompt FIXED across all pipelines."""
    client, deployment = generator_client()
    context_block = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    messages = [
        {"role": "system", "content": "Answer ONLY from the provided context. "
                                       "If the context is insufficient, say so."},
        {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {query}"},
    ]
    resp = client.chat.completions.create(model=deployment, messages=messages, temperature=0)
    return resp.choices[0].message.content


def ragas_llm_and_embeddings():
    """LangChain wrappers RAGAS consumes for judge + internal embeddings.

    VERIFY against the PINNED ragas version: 0.2.x wants ragas-wrapped objects
    (`LangchainLLMWrapper`, `LangchainEmbeddingsWrapper`). Check the docs for
    the exact version in the lockfile before relying on this.
    """
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

    llm = AzureChatOpenAI(
        azure_deployment=_require("AZURE_JUDGE_DEPLOYMENT"),
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        temperature=0,
    )
    emb = AzureOpenAIEmbeddings(azure_deployment=_require("AZURE_EMBEDDING_DEPLOYMENT"))
    return llm, emb
