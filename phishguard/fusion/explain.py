"""MEMBRE 3 - Explication et conseils par LLM (Ollama, en local)."""
import json
import urllib.request

from phishguard.common.contracts import GlobalResult

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:latest"

VERDICTS = {
    "eleve": "Risque élevé de phishing : n'agissez pas avant d'avoir vérifié.",
    "moyen": "Risque moyen : vérifiez avant toute action.",
    "faible": "Risque faible, mais pas nul : restez prudent.",
}

PROMPTS = {
    "A": """Explique en français ce résultat d'analyse de phishing et donne des conseils.
Niveau de risque : {level}
Score : {score}
Indices : {indices}""",

    "B": """Signes repérés dans un message analysé par un outil anti-phishing : {indices}
Donnez exactement 3 conseils de prudence à la personne qui l'a reçu.
Écrivez en français simple, en vouvoyant, avec un tiret par conseil, sans introduction.
Ne dites jamais que le message ou un lien est sûr. N'inventez aucun autre signe.""",
}


def build_prompt(result: GlobalResult, version: str) -> str:
    return PROMPTS[version].format(
        level=result.level,
        score=f"{result.score:.0%}",
        indices="; ".join(result.indices) or "aucun",
    )


def explain(result: GlobalResult, version: str = "B") -> str:
    data = {"model": MODEL, "prompt": build_prompt(result, version),
            "stream": False, "options": {"temperature": 0}}
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(data).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            texte = json.load(response)["response"].strip()
    except (OSError, ValueError, KeyError):
        texte = ("Explication indisponible (LLM non joignable). "
                 "Ne cliquez sur aucun lien avant vérification.")

    if version == "A":
        return texte
    if result.indices:
        signes = "\n".join(f"- {i}" for i in result.indices)
    else:
        signes = "- Aucun signe précis : le niveau vient du score du modèle."
    return (f"**Verdict :** {VERDICTS[result.level]}\n\n"
            f"**Signes repérés :**\n\n{signes}\n\n"
            f"**Conseils :**\n\n{texte}")