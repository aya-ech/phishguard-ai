"""Télécharge le CSV officiel UCI 967 sans accéder aux URL qu'il contient."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path


SOURCE = "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "urls"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = RAW_DIR / CSV_NAME
    with tempfile.TemporaryDirectory(prefix="phiusiil-") as tmp:
        archive_path = Path(tmp) / "dataset.zip"
        csv_path = Path(tmp) / CSV_NAME
        with urllib.request.urlopen(SOURCE, timeout=120) as response, archive_path.open("wb") as target:
            if response.status != 200:
                raise RuntimeError(f"UCI a répondu avec le code {response.status}")
            while block := response.read(1024 * 1024):
                target.write(block)

        with zipfile.ZipFile(archive_path) as archive:
            members = [member for member in archive.infolist() if Path(member.filename).name == CSV_NAME]
            if len(members) != 1:
                raise RuntimeError(f"CSV attendu absent ou ambigu : {CSV_NAME}")
            member = members[0]
            if member.is_dir():
                raise RuntimeError("L'entrée CSV de l'archive est un dossier")
            # ZipFile.open vérifie également le CRC32 à la fin de la lecture.
            with archive.open(member) as source, csv_path.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
            if csv_path.stat().st_size != member.file_size:
                raise RuntimeError("Taille du CSV différente de celle annoncée dans l'archive")

        official_hash = sha256_file(csv_path)
        if destination.exists():
            if destination.stat().st_size != csv_path.stat().st_size or sha256_file(destination) != official_hash:
                raise RuntimeError("Le CSV local diffère du fichier officiel ; aucun écrasement effectué")
            action = "CSV local conservé, identique aux octets officiels"
        else:
            os.replace(csv_path, destination)
            action = "CSV officiel enregistré"

        print(action)
        print(f"Source : {SOURCE}")
        print(f"Archive SHA-256 : {sha256_file(archive_path)}")
        print(f"CSV : {destination}")
        print(f"Taille CSV : {destination.stat().st_size} octets")
        print(f"CSV SHA-256 : {official_hash}")


if __name__ == "__main__":
    main()
