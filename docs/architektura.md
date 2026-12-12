# Architektúra

## Hlavná myšlienka

Pôvodný skript robí všetko pri každom spustení: načíta ~100 MB, vyčistí, spojí, spočíta korelácie a vypíše výsledok. Pre aplikáciu sa práca delí na dve časti:

| | Dávka (offline) | Obsluha (online) |
|---|---|---|
| Čo | stiahnuť, vyčistiť, skontrolovať, spočítať podobnosti pre **všetky** knihy | nájsť knihu, vrátiť hotové odporúčania |
| Kedy | podľa plánu alebo keď prídu nové dáta | pri každej požiadavke |
| Rýchlosť | minúty stačia | milisekundy |

Dávka zapíše model (top 20 podobných kníh pre každú knihu) do súborov, API ich iba číta. Obe časti sa dajú meniť a nasadzovať samostatne.

## Prototyp (tento repozitár)

```mermaid
flowchart LR
  K[Kaggle dataset<br/>Books, Ratings, Users]

  subgraph BATCH[Dávka: python -m bookrec pipeline]
    D[download + ingest<br/>kópia + checksum]
    C[clean<br/>oprava textu, ISBN, rokov,<br/>spojenie vydaní]
    Q{kontroly kvality}
    M[train<br/>item-item podobnosť]
  end

  subgraph DATA[data/]
    R[(raw<br/>pôvodné súbory)]
    S[(clean<br/>Parquet tabuľky)]
    G[(model<br/>top 20 pre knihu)]
  end

  subgraph SERVE[Obsluha: python -m bookrec serve]
    API[FastAPI<br/>/search /recommend /health]
    FE[Webová stránka]
  end

  K --> D --> R --> C --> Q
  Q -- OK --> S --> M --> G
  G -- načíta pri štarte --> API
  API <--> FE
```

| Časť | Súbor | Čo robí |
|---|---|---|
| download | `download.py` | stiahne zip z Kaggle, uloží ho iba ak je celý |
| ingest | `ingest.py` | skopíruje súbory bez zmeny, zapíše checksumy; ak sa nezmenili, nič nerobí |
| clean | `clean.py` | opraví dáta, spojí vydania do diel, rozdelí hodnotenia |
| kontroly | `quality.py` | unikátne kľúče, hodnotenia 1–10, existujúce odkazy, minimálny počet riadkov; pri chybe sa nič neuloží |
| train | `model.py` | riedka matica čitateľ × kniha, upravený kosínus, min. 3 spoloční čitatelia, top 20; najpopulárnejšie knihy ako záloha |
| API | `api.py`, `serving.py` | vyhľadávanie (aj s preklepmi) a odporúčania |
| web | `static/index.html` | vyhľadávacie pole a zoznam odporúčaní |

## Produkčná verzia (nepostavená, ďalší krok)

```mermaid
flowchart LR
  SRC[Zdroje<br/>hodnotenia, katalóg] --> ING[Ingest]
  ING --> BR[(Bronze Delta)]
  BR --> SV[(Silver Delta<br/>kontroly kvality)]
  SV --> TR[Tréning<br/>PySpark]
  TR --> ML[MLflow<br/>verzie modelu]
  ML --> GD[(Gold<br/>odporúčania)]
  GD --> KV[(Redis / Postgres)]
  KV --> API[API kontajner]
  API --> WEB[Web]
  ORCH[Databricks Workflows / Airflow] -.plánuje.-> ING
  ORCH -.-> TR
```

| Prototyp | V produkcii |
|---|---|
| priečinky v `data/` | S3 / ADLS, Delta tabuľky |
| pandas | PySpark |
| kontroly v Pythone | Delta constraints / Great Expectations |
| verzie modelu v priečinkoch | MLflow registry |
| príkaz `pipeline` | naplánovaný job (Databricks Workflows, Airflow) |
| model v pamäti API | key-value úložisko, obnovené po každom tréningu |
| vždy všetky dáta | inkrementálne načítanie nových hodnotení |
