"""Compare les prompts A et B sur les memes exemples."""
from phishguard.common.config import REPORTS
from phishguard.common.contracts import GlobalResult
from phishguard.fusion.explain import explain

CAS = [
    GlobalResult(0.95, "eleve", ['Ton urgent : "urgent"', 'Menace de blocage : "suspended"',
                                 "Presence d'un lien"]),
    GlobalResult(0.45, "moyen", ["Presence d'un lien"]),
    GlobalResult(0.02, "faible", []),
]

if __name__ == "__main__":
    sortie = []
    for i, cas in enumerate(CAS, 1):
        for version in ("A", "B"):
            bloc = f"\n=== Cas {i} ({cas.level}) - Prompt {version} ===\n{explain(cas, version)}"
            print(bloc)
            sortie.append(bloc)
    fichier = REPORTS / "fusion" / "comparaison_prompts.txt"
    fichier.write_text("\n".join(sortie), encoding="utf-8")