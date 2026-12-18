# Handoff pentru Claude: proiectul DE-LU Energy Forecasting

> **Pentru agentul care preia:** citește tot fișierul înainte de orice acțiune. Vorbește cu George în **română**, concis. Toate livrabilele tehnice (cod, docstring-uri, README, notebook-uri, figuri, slide-uri, simulator) rămân în **engleză**.
> **Stare la:** 18 decembrie 2026, după merge-ul PR #1 și PR #2 în `main` (`16cdc73`).

---

## 1. Despre ce e vorba

- **Test tehnic de Data Science** cu temă liberă. George l-a construit ca pe un proiect de desk de trading de energie.
- **Date reale:** Kaggle `williamdennis/de-lu-electricity-market` (EPEX SPOT DE-LU, 2019–2025). Datele brute au 61.369 de rânduri × 76 de coloane. După curățare rămân 61.368 de ore locale (Europe/Berlin).
- **Patru motoare:**
  1. **E1 cerere:** ansamblu care învață eroarea prognozei TSO.
  2. **E2 preț:** ansamblu pe preț minus ancora de 7 zile, plus clasificatori pentru preț ≤ 0 și > €150.
  3. **E3 bani:** MILP HiGHS pentru o baterie de ±100 MW / 400 MWh și un hedge newsvendor pe un portofoliu de 1.000 MW.
  4. **E4 Gemini:** memo zilnic pentru trader, verificat de reguli deterministe.
- **Validare:** walk-forward pe 2023–2024 și 4 reantrenări trimestriale pe 2025 (8.760 de ore), cu embargo de 48 h (47 h UTC la reantrenarea din aprilie).
- **Repo:** `https://github.com/GeorgeBocioroaga/energy_m`. Repo-ul pare **public**: pagina se vede fără autentificare.

## 2. Reguli care nu se negociază

Sunt cerințele originale ale lui George. Orice schimbare trebuie să le respecte.

1. **Doar date reale.** Nu inventa rânduri, metrici sau cifre.
2. **Ora-limită D-1 10:00 Europe/Berlin.** Se aplică pe toate cele 62 de coloane realizate sau cuplate. Testele `tests/test_no_leakage.py` și celula 11 din notebook trebuie să treacă.
3. **`SEED = 42`** peste tot.
4. **Gemini:**
   - doar SDK-ul `google-genai >= 3.5.0`;
   - modelele `gemini-decision-1`, `gemini-4-hydrogen` și `gemini-3.5-flash-lite`;
   - **niciodată** `google-generativeai`, `generate_content` sau modelele `gemini-1.5/2.0/2.5`.
5. **Cheia `GEMINI_API_KEY`:**
   - se citește doar din `.env`, prin `python-dotenv`;
   - nu se afișează, nu se loghează și nu se scrie în niciun fișier sau output;
   - `.env` e în `.gitignore`; există doar `.env.example`.
6. **O singură sursă pentru cifre:** `reports/metrics_summary.json`. README-ul, notebook-urile, deck-urile și simulatorul își iau cifrele programatic de acolo, prin scripturile `scripts/build_*.py`. Nu edita cifre de mână în livrabile.
7. **Fără căi locale** de tip `C:\Users\...` în cod sau în output-uri.
8. **Livrabilele trebuie să pară scrise de un Senior Data Scientist.** Fără clișee AI și fără liniuțe lungi (em dash). Cuvinte interzise: delve, robust, seamless, leverage, utilize, harness, holistic, cutting-edge, paradigm, comprehensive, actionable insights.
9. **Nu suprascrie v1:** nici `scripts/build_presentation.py`, nici `deliverables/Executive_Presentation_Energy_AI_Trading.pptx`. Deck-ul nou e v2.
10. **Commit și push** doar când George cere. Mesajele de commit se termină cu linia `Co-Authored-By` a modelului.

## 3. Mediul de lucru (Windows)

- PowerShell 5.1: **nu** folosi `&&`. Rulează Python cu `uv run python ...` și testele cu `uv run pytest`.
- Din Git Bash merge și `.venv/Scripts/python`, cu `PYTHONIOENCODING=utf-8`. `cd` în rădăcina proiectului mai întâi.
- `pytest` are `-q` în `pyproject.toml`. Pentru un rezumat: `uv run pytest -p no:cacheprovider -rA`.
- **Ultima stare verificată:** 43 de teste trec.

### Comenzi principale

| Ce vrei | Comanda | Durată |
|---|---|---|
| Pipeline complet (reantrenează tot) | `uv run python scripts/run_pipeline.py` | ~15 min |
| Recalculează E3/E4 fără reantrenare | `uv run python scripts/refresh_decisions.py` (opțiuni: `--refresh-gemini`, `--no-figures`) | ~2 min |
| Regenerează doar memo-urile Gemini | `uv run python scripts/refresh_gemini.py` | apeluri API |
| Simulatorul HTML | `uv run python scripts/build_dashboard.py` | secunde |
| README | `uv run python scripts/build_readme.py` | secunde |
| Deck v2 (14 slide-uri, STE 80%) | `uv run python scripts/build_presentation_v2.py` | secunde |
| Ambele notebook-uri, executate | `uv run python scripts/build_notebook.py` | ~15 min |
| Copii pentru email | `uv run python scripts/package_submission.py` | secunde |

**Date:** `data/raw/` și fișierele `data/processed/*.parquet` / `*.pkl` nu sunt în git. `refresh_decisions.py` are nevoie de `data/processed/figure_context.pkl` și `reports/predictions_2025_hourly.parquet`. Pe o mașină nouă, rulează întâi pipeline-ul complet; el descarcă datele de pe Kaggle.

## 4. Structura repo-ului

- `src/`: logica.
  - `config.py`: constante și parametrii bateriei.
  - `data_loader.py`, `preprocessing.py`: curățarea D1–D6.
  - `features.py`: cele 114 variabile, selecția în 3 etape, testul de stres meteo.
  - `validation.py`: fold-urile, Diebold-Mariano, `holdout_refit_report`.
  - `ml_core.py`, `models_demand.py`, `models_price.py`: modelele.
  - `decision_engine.py`: MILP, hedge-ul, `financial_summary`, `engine3_kpis`.
  - `explainability.py`: SHAP.
  - `gemini_advisor.py`: Gemini și cele 15 verificări.
  - `econometrics.py`, `plotting.py`, `labels.py`.
- `scripts/`: rularea și generatorii de livrabile (tabelul de mai sus).
- `tests/`: calitatea datelor, leakage, modele și optimizare, scanarea de secrete.
- `reports/`: `metrics_summary.json`, `gemini_cached_briefings.json`, cele 14 figuri.
- `notebooks/`: notebook-ul modular și `Standalone_Submission_Notebook.ipynb`.
- `deliverables/`: deck-ul v1, deck-ul v2 (`..._v2_STE80.pptx`) și simulatorul HTML.
- `final_submission/`: pachetul vechi (deck v1 cu 12 slide-uri, înainte de audit). **Neactualizat.**
- `final_versiune_gpt/`: pachetul editat separat cu ChatGPT (README, notebook, deck cu 14 slide-uri, simulator, zip).
- `handoff_gemini.md`: handoff-ul scris de sesiunea Antigravity/Gemini.
- `GHID_INTERVIU_DISCURS_SI_CELULE.md`: ghidul de interviu mai vechi, cu discursul de 2 minute.
- `GHID_INTREBARI_TEHNICE_SI_CELULE_GPT.md`: rolul fiecărei celule din notebook-ul GPT și 57 de întrebări tehnice cu răspunsuri.

**Doar local, nu în git:**
- `FINAL_DE_TRIMIS_GEORGE_BOCIOROAGA/`: notebook-ul standalone, deck-ul v2 și simulatorul, toate după audit. Se refac din `notebooks/`, `deliverables/` și `scripts/build_presentation_v2.py`.
- `RAPORT_PENTRU_ARHITECT.md`: raportul unei etape anterioare.
- `.env`.

## 5. Ce s-a făcut în ultima sesiune Claude (PR #2, acum în `main`)

Răspuns la două audituri externe ale commit-ului `67f1a8d` (unul tehnic, unul de evaluare a pachetului). Nu s-a reantrenat nimic.

- **τ static ex-ante.** Reperul τ fix al hedge-ului vine acum din prețurile din 2024 (0,7038), nu din media τ din 2025. Economia rămâne €1,48m; împărțirea devine €627.935 (τ fix) + €856.712 (comutare pe regim).
- **Repere numite.** €2,81m = €1,33m (bateria față de același MILP pe prețuri D-7) + €1,48m (hedge-ul față de o ofertă P50). S-a adăugat și varianta cu un singur reper D-7: €8,74m brut, €8,73m după uzură.
- **15 verificări Gemini** (erau 14):
  - bateria se verifică oră cu oră pe planul MILP;
  - valorile pe blocuri trebuie să fie la ±1 MW de plan;
  - fiecare cifră din textul memo-ului trebuie să existe în pachetul de date.
  Simulatorul are o copie JS a verificărilor, cu paritate testată (36 de cazuri, 0 diferențe).
- **Memo-uri regenerate.** Toate 4 sunt live, 15/15, scrise de `gemini-3.5-flash-lite`, pentru că `gemini-4-hydrogen` a dat timeout.
- **`holdout_refits` în metrice.** Câte ore din 2025 a văzut fiecare reantrenare: 0 / 2.112 / 4.295 / 6.503.
- **Formulări corectate** în README, notebook-uri și deck-ul v2:
  - fără afirmația „2025 nevăzut”;
  - asociere, nu cauzalitate;
  - completarea înapoi a primelor ore din 2019 e menționată;
  - fluxul cloud e marcat ca propunere;
  - decizia e un pilot în umbră de 90 de zile, cu praguri.
  README-ul are o secțiune nouă, „Known limits”.

## 6. Ce rămâne deschis

1. **Ce versiune se trimite.** Aici există o contradicție:
   - `handoff_gemini.md` recomandă `final_versiune_gpt/`.
   - Claude a recomandat pachetul post-audit (`FINAL_DE_TRIMIS_...`): versiunea GPT corectează doar textul și păstrează τ-ul static din 2025 și cele 14 verificări vechi.
   - Varianta de mijloc: pachetul post-audit plus un README scurt și un zip, în stilul versiunii GPT. **Nu s-a făcut încă.** George decide.
2. **Puncte P1 din audit care cer reantrenare** (nefăcute, trecute la „Known limits”):
   - media de scalare a portofoliului și ponderile ansamblului folosesc și 31 decembrie după 10:00;
   - embargo-ul e calculat în zile locale, nu în ore UTC.
3. **Puncte P2 nefăcute:** fixarea versiunilor exacte ale pachetelor în notebook și altele mai mici din audit.
4. **Pachete vechi:** `final_submission/`, zip-ul și deck-ul v1 au încă cifrele vechi (de exemplu împărțirea €628.968 / €855.680). Nu le modifica fără cererea lui George.
5. **Igiena repo-ului înainte de a trimite link-ul GitHub:** fișierele de handoff și ghidurile de interviu sunt vizibile public. Dacă evaluatorii primesc link-ul repo-ului, George poate vrea să le scoată.

## 7. Capcane întâlnite

- Verificarea de cifre din memo confirmă că o cifră **există** în date, nu că e folosită corect. De exemplu, „EUR 200/MWh” a trecut doar pentru că SoC-ul de start e 200.
- `refresh_decisions.py` refolosește Pilonul 1 din metrice, pentru că fold-ul de validare al semnalului de dispecerat nu e salvat. Scriptul verifică (assert) că τ și economia din hedge coincid cu rularea salvată.
- Renderul local al deck-ului (`python-pptx` → PNG) e aproximativ. Verifică textele cu scriptul de verificare a cifrelor, nu doar vizual.
- `gemini-4-hydrogen` dă des timeout sau 503. Failover-ul pe `flash-lite` e comportamentul normal.
- Git Bash și Python pe Windows: `/tmp/...` nu e `C:/tmp`. În scripturi folosește căi relative sau `C:/...`.
