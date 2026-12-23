"""MEMBRE 1 - Construit train / val / test / externe.

Mettre les CSV Kaggle dans data/raw/emails, puis, depuis la racine :
    python -m phishguard.email_model.prepare_data
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from phishguard.common.config import DATA_PROCESSED, DATA_RAW, SEED
from phishguard.email_model.preprocessing import clean_text

# Adapter si les noms de fichiers different apres le telechargement
SOURCES = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]
EXTERNAL = "SpamAssasin"     # jamais vu a l'entrainement
MAX_PER_SOURCE = 8000


def load_sources(folder) -> pd.DataFrame:
    frames = []
    for name in SOURCES:
        path = folder / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Fichier manquant : {path}")
        d = pd.read_csv(path)
        missing = {"subject", "body", "label"} - set(d.columns)
        if missing:
            raise ValueError(f"{name} : colonnes absentes {missing}, trouvees {list(d.columns)}")
        text = d["subject"].fillna("") + " " + d["body"].fillna("")
        frames.append(pd.DataFrame({"text": text.map(clean_text),
                                    "label": d["label"].astype(int), "source": name}))
    df = pd.concat(frames, ignore_index=True)
    # Dedoublonnage AVANT la separation, sinon fuite entre train et test
    return df[df["text"].str.len() > 20].drop_duplicates("text").reset_index(drop=True)


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    external = df[df["source"] == EXTERNAL]
    internal = df[df["source"] != EXTERNAL].sample(frac=1, random_state=SEED)
    internal = internal.groupby("source").head(MAX_PER_SOURCE)
    strata = internal["source"] + "_" + internal["label"].astype(str)
    train, rest = train_test_split(internal, test_size=0.30, stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=strata.loc[rest.index],
                                 random_state=SEED)
    return {"train": train, "val": val, "test": test, "externe": external}


def main():
    df = load_sources(DATA_RAW / "emails")
    print(pd.crosstab(df["source"], df["label"]), "\n")
    out = DATA_PROCESSED / "emails"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in split(df).items():
        part.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:8s} {len(part):6d} e-mails, {part['label'].mean():.1%} de label 1")


if __name__ == "__main__":
    main()
