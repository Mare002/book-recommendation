# Code review: `original/book_rec.py`

## Čo skript robí

1. Načíta hodnotenia a vyhodí nulové.
2. Načíta knihy, spojí ich s hodnoteniami cez ISBN, všetok text zmení na malé písmená.
3. Nájde čitateľov, ktorí hodnotili *The Fellowship of the Ring* (203 ľudí).
4. Vezme všetky knihy, ktoré títo ľudia hodnotili, a nechá tie s aspoň 8 hodnoteniami.
5. Spočíta Pearsonovu koreláciu každej knihy so Spoločenstvom prsteňa.
6. Vypíše 10 najlepších a 10 najhorších.

Teda **item-item collaborative filtering, natvrdo pre jednu knihu.**

## Plusy

- **Dobrá voľba metódy.** Item-item podobnosť je jednoduchá a dá sa vysvetliť („kto čítal X, čítal aj Y“).
- **Vyhadzuje hodnotenie 0.** V tomto datasete 0 znamená iba interakciu, nie známku (716 109 z 1 149 780 riadkov).
- **Pracuje s názvami, nie ISBN,** takže časť vydaní tej istej knihy sa spočíta spolu.
- **Minimum 8 hodnotení** proti koreláciám z pár ľudí.
- **Priemeruje duplicitné hodnotenia** toho istého čitateľa.

## Mínusy

### Nebeží

| Problém | Oprava |
|---|---|
| `error_bad_lines=False` bolo v pandas 2.0 odstránené | `on_bad_lines="warn"` |
| `.groupby(...).mean()` na tabuľke s textovým stĺpcom padá od pandas 2.0 | vybrať iba číselný stĺpec |
| `x.dtype == 'object'` je na pandas 3 pre text False, nič sa nezmení na malé písmená a Spoločenstvo sa nenájde | `pd.api.types.is_string_dtype` |
| cesty `Downloads/...` natvrdo | konfigurácia |

### Dáta a správnosť

| Problém | Dopad |
|---|---|
| zlé riadky sa ticho zahodia | nikto nevie, koľko dát sa stratilo |
| text je dvakrát zle zakódovaný (`KÃ?Â¶nig` namiesto `König`), `cp1251` to nerieši | knihy s diakritikou sú rozbité a nespoja sa |
| HTML entity (`&amp;`) v 4 870 názvoch | `Tom &amp; Jerry` a `Tom & Jerry` sú dve knihy |
| rovnaký názov = jedna kniha, aj keď majú rôznych autorov (`selected poems`: 26 autorov) | korelácie miešajú nesúvisiace knihy; kľúč má byť názov + autor |
| presná zhoda názvu nenájde iné vydania (Spoločenstvo má viac variantov názvu) | časť čitateľov chýba, pokračovania sa do výsledku nedostanú |
| korelácia stačí z 2 spoločných čitateľov | náhodná 1.0 z dvoch ľudí vyhrá |
| priemerné hodnotenie len od fanúšikov Tolkiena | skreslené |

### Inžinierstvo

| Problém | Prečo vadí |
|---|---|
| jedna kniha natvrdo | aplikácia musí odpovedať pre hocijakú knihu |
| všetko sa počíta pri každom spustení | sekundy na požiadavku; podobnosti treba spočítať vopred |
| cyklus `for` cez celú tabuľku pre každú knihu | pomalé; riedka matica spočíta všetky páry naraz |
| žiadne funkcie, logy, testy, konfigurácia | nedá sa plánovať, testovať ani znovu použiť |
| mŕtvy kód (`worst_list`, `head()`, `print` vypíše iba názov) | mätie ďalšieho čitateľa |

## Ako to rieši nové riešenie

| Problém | Kde |
|---|---|
| nebeží, natvrdo, bez testov | balík s CLI, logmi a testami (`src/bookrec/`) |
| kvalita dát | `clean.py` + `quality.py`, každá zmena sa spočíta v `clean_report.json` |
| názov vs. kniha, vydania | `work_id` = upravený názov + priezvisko autora; vyhľadávanie s preklepmi |
| malé prekryvy | minimálne 3 spoloční čitatelia a tlmenie podobnosti `n / (n + 10)` |
| rýchlosť | podobnosti pre všetky knihy naraz v dávke, API iba číta |
