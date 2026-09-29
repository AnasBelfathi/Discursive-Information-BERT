"""Download the NLTK resources used by the meta-discourse scoring function.

Run once after install:  python -m dalm.setup_nltk
"""
import nltk


def main():
    for pkg in ["stopwords", "punkt", "punkt_tab"]:
        try:
            nltk.download(pkg, quiet=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not download {pkg}: {exc}")


if __name__ == "__main__":
    main()
