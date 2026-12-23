"""MEMBRE 3 - Explication et conseils par LLM."""
from phishguard.common.contracts import GlobalResult


def explain(result: GlobalResult) -> str:
    # TODO membre 3 : appeler le LLM (ex. Ollama) et comparer 2 prompts.
    # N'envoyer que result.indices : le LLM ne doit pas inventer d'autres indices.
    if not result.indices:
        return "Aucun indice transmis par les modeles pour le moment."
    return "Indices observes :\n" + "\n".join(f"- {i}" for i in result.indices)
