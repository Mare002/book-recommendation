# Odporúčanie kníh

Riešenie úlohy DataSentics Data Engineer: z prototypu juniora (`original/book_rec.py`) aplikácia, kde zadáš obľúbenú knihu a dostaneš zoradený zoznam odporúčaní.

| Časť zadania | Kde to je |
|---|---|
| Schéma architektúry | [docs/architektura.md](docs/architektura.md) |
| Code review skriptu juniora | [docs/code_review.md](docs/code_review.md) |
| Stiahnutie dát a zlepšenie kvality | `src/bookrec/download.py`, `ingest.py`, `clean.py`, `quality.py` |
| Prototyp (model + API) | `src/bookrec/model.py`, `serving.py`, `api.py` |
| Webová stránka | `src/bookrec/static/index.html` |
| Prezentácia | [prezentacia/prezentacia.pptx](prezentacia/prezentacia.pptx) |

## Spustenie

Potrebný je Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python -m bookrec pipeline        # stiahne dáta z Kaggle, vyčistí ich a natrénuje model (~1 min)
python -m bookrec serve           # http://127.0.0.1:8000
```

Príkazy spúšťaj z koreňa repozitára s aktivovaným `.venv` (v novom okne treba znova `.venv\Scripts\activate`). Bez neho Python hlási `No module named bookrec` alebo chýbajúce balíky.

Na stiahnutie z Kaggle netreba účet ani token. Ak už máš zip z Kaggle, nastav `BOOKREC_SRC_KAGGLE=cesta/k/archive.zip` a nič sa nesťahuje.

Testy: `pytest`

## Ako to funguje

```
download -> ingest -> clean + kontroly kvality -> train -> API + web
```

1. **download** – stiahne verejný dataset z Kaggle a overí, že zip je celý.
2. **ingest** – skopíruje súbory bez zmeny do `data/raw/<dátum>/` s checksumami.
3. **clean** – opraví pokazené kódovanie, HTML entity, ISBN, roky a posunuté riadky; spojí vydania tej istej knihy do jedného „diela“ (názov + autor); oddelí hodnotenia 1–10 od nulových. Výsledok sa uloží iba ak prejdú všetky kontroly kvality.
4. **train** – podobnosť kníh podľa toho, ako ich hodnotili tí istí čitatelia (item-item, upravený kosínus), pre všetky knihy naraz. Pre každú knihu uloží 20 najpodobnejších.
5. **serve** – API a web iba čítajú hotové výsledky, odpoveď je v milisekundách.

Každý krok zapisuje do vlastného priečinka v `data/` (nie je v gite) s verziou a ukazovateľom `LATEST`.

## Výsledok pre Spoločenstvo prsteňa

| # | Kniha | Spoloční čitatelia |
|---|---|---|
| 1 | The Return of the King | 85 |
| 2 | The Two Towers | 88 |
| 3 | The Hobbit | 20 |
| 4 | Harry Potter and the Chamber of Secrets | 36 |
| 5 | The Hobbit (iné vydanie) | 41 |

Pôvodný skript na aktuálnom pandas nebeží (pozri code review) a pokračovania Pána prsteňov medzi odporúčaniami nemal, lebo vydania kníh nespájal.

## Štruktúra

```
original/          skript juniora bez zmeny
src/bookrec/       kód aplikácie
tests/             testy (pytest)
docs/              architektúra a code review
prezentacia/       slajdy
```
