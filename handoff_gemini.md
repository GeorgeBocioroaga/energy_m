# Handoff Context — Energy Forecasting & AI Procurement Project

> **Scop:** Fișier de handoff pentru continuarea conversației Antigravity de pe alt dispozitiv (laptop).  
> **Instrucțiune pentru agentul nou:** Citește acest fișier și continuă în rolul de **Principal / Staff Data Science & ML Architect**, comunicând concis și direct în **română** cu George (toate livrabilele tehnice și prezentările rămân în **engleză executivă/tehnică curată**).

---

## 1. Context Proiect & Obiectiv
- **Candidat:** George Bocioroagă (Senior Data Scientist, 5+ ani experiență în prognoză consum/preț energie, pipeline-uri ML, GCP BigQuery/Cloud Run, Dash/Plotly, Power BI, recomandări AI).
- **Test tehnic:** Open-ended Data Science Technical Assessment (cerințe: dataset open-source Kaggle, problem statement + use case, explorare & modelare în Jupyter Notebook + Python, prezentare scurtă PPT/raport, livrare în 72h).
- **Public țintă:** Evaluatori **tehnici** (vor să vadă abordarea, rigoarea metodologică și skill-urile de Senior, fără să se plictisească cu pereți de text).
- **Repository GitHub:** `https://github.com/GeorgeBocioroaga/energy_m` (branch `main`).
- **Dataset sursă (Kaggle):** `https://www.kaggle.com/datasets/williamdennis/de-lu-electricity-market`
  - EPEX SPOT DE-LU (Germania–Luxemburg), 2019–2025: `61,368` ore locale (`Europe/Berlin`) după eliminarea unui rând de graniță 2026.
  - Cutoff strict de informație: `D-1 10:00 Europe/Berlin` (înainte de Gate Closure `12:00 CET`).
  - Evaluare walk-forward trimestrială pe 2025 (`8,760` ore, 4 reantrenări: 1 ian, 1 apr, 1 iul, 1 oct, cu 2 zile calendaristice purge — `47h` UTC în aprilie la trecerea la ora de vară).

---

## 2. Rezultate Auditate (`reports/metrics_summary.json`)
Toate cifrele sunt verificate și reproduse (`uv run pytest -q` → **43 passed**, 0 defecte P0 în auditul extern):

1. **Engine 1 — Demand Forecast** (ensemble 4 paradigme: Spline Ridge, Optuna LightGBM, CatBoost, PyTorch 24h Net + Rolling 60-day CQR `[D-61, D-2]`):
   - **`1,117.2 MW` MAE** vs. **`1,944.0 MW`** prognoza oficială ENTSO-E (**`-42.5%`**, HAC Diebold-Mariano `DM = -15.33`, `p = 4.5e-53`).
   - Calibrare P10–P90: **`80.16%` acoperire** (`0` quantile crossings).
   - Stress test zgomot meteo AR(1) simulat: **`-0.04%`** impact pe demand MAE.

2. **Engine 2 — Price & Extreme Regimes Forecast**:
   - **`€12.07/MWh` MAE** vs. `€32.83/MWh` reper săptămânal D-7 (**`-63.2%`**); comparație onestă cu LightGBM singur (`€12.13/MWh`, `p = 0.49` — neconcludent statistic).
   - Calibrare P10–P90: **`81.40%`**.
   - Detectare regimuri extreme:
     - Preț `<= €0/MWh` (`654` ore: `576` strict negative până la `−€250.32/MWh` + `78` ore la `€0`): **`ROC-AUC = 0.984`** (`PR-AUC = 0.853`).
     - Scarcity spike `> €150/MWh` (vârf până la `+€583.40/MWh`): **`ROC-AUC = 0.986`**.
   - Econometrie: `Spearman r = 0.86` (residual load vs. price), KPSS respinge staționaritatea pe preț brut (`p = 0.01`), nu o respinge pe diferența față de reperul de 7 zile (`p = 0.10`).

3. **Engine 3 — Battery MILP & Volume Risk Hedge** (portofoliu `1,000 MW` + baterie `±100 MW / 400 MWh`, `92%` round-trip efficiency, neutralitate zilnică `200 MWh`, MILP binar `scipy.optimize.milp` care interzice încărcarea/descărcarea simultană):
   - **Valoare brută combinată 2025:** **`€15.30m`** (`€13.81m` arbitraj brut baterie + `€1.48m` economie dezechilibru).
   - **Avantaj pur ML (`€2.81m/an`) — două repere separate (etichetate explicit):**
     - **Pilon 1 (Baterie):** **`+€1.33m`** peste reperul **`D-7`** (`€13.81m` vs. `€12.49m`, `598` cicluri la `€0.50/MWh` uzură; la `€10/MWh` uzură optimizatorul alege alt program cu `394` cicluri și **`€9.77m`** net).
     - **Pilon 2 (Hedge dinamic):** **`+€1.48m`** economii față de oferta mediană **`P50`** (`€3.28m` vs. `€4.76m`), reducând costul mediu pe cele mai slabe 5% zile (`CVaR95`) cu **`-43.7%`**. Circular 7-day block bootstrap (2,000 iterații): `95% CI = €1.14m – €1.85m`.

4. **Engine 4 — Gemini Trading Copilot**:
   - SDK `google-genai >= 3.5.0`: `gemini-decision-1` (risk scoring) + failover ordonat `("gemini-4-hydrogen", "gemini-3.5-flash-lite")`.
   - Toate cele 4 memorii salvate din cache au fost generate de **`gemini-3.5-flash-lite`** (`all_live: true`, `14/14` verificări deterministe trecute pe câmpuri structurate, limite EPEX `[-500, +4000] €/MWh`, limite baterie și formulare).

---

## 3. Stare Livrabile & Decizia Curentă
În repo există acum două pachete comparate:
- `final_submission/` — varianta inițială (12 slide-uri).
- **`final_versiune_gpt/`** — **varianta recomandată pentru trimitere**, construită pe baza auditului extern și rafinată în stil **80% ASD-STE100 (Simplified Technical English)**:
  1. `final_versiune_gpt/README.md` — ghid curat (33 linii), link Kaggle clicabil, repere separate `D-7` și `P50`, ipoteze transparente.
  2. `final_versiune_gpt/DE_LU_Energy_Forecasting_Presentation.pptx` — **14 slide-uri** (~95 cuvinte/slide, 0 suprapuneri, `3.22 MB`). Include 2 slide-uri noi de context (Slide 3 pe ziua reală `11 May 2025`: `−€250.32/MWh` la 13:00 → `+€124.86/MWh` la 20:00; Slide 4 fluxul în 4 pași) + toate corecțiile P1 din audit (`42.5%`, `p = 0.49`, `bfill` inițial 2019, cele 4 reantrenări 2025, `Flash Lite`, `Measure / Stop / Continue`).
  3. `final_versiune_gpt/DE_LU_Energy_Forecasting.ipynb` — standalone (35 celule, 0 erori, 0 importuri `src`, link Kaggle, versiuni testate în Celula 1).
  4. `final_versiune_gpt/Energy_Trading_Desk_Simulator.html` — simulator offline în browser, link Kaggle, etichetă explicită `100 MW / 400 MWh` pe recomandările salvate din cache.
  5. `final_versiune_gpt/George_Bocioroaga_Data_Science_Assessment.zip` — **`7.69 MB`**, CRC verificat, identic octet cu octet cu cele 4 fișiere de mai sus.

---

## 4. Pași Rămași / Următoarele Acțiuni Posibile pe Laptop
1. **Verificare vizuală rapidă** de 30 secunde în PowerPoint / Google Slides pe `final_versiune_gpt/DE_LU_Energy_Forecasting_Presentation.pptx` (în special Slide 3 și Slide 4).
2. **Pregătire interviu tehnic:** exersat explicațiile pe cele 3 întrebări de aprofundare din audit (1. dovezi disponibilitate prognoze meteo la 10:00; 2. recalcularea avantajului de `€2.81m` pe un singur reper și aceleași costuri de uzură; 3. fezabilitatea orară MILP vs. mediile pe blocuri).
3. **Igienă repo înainte de trimiterea link-ului GitHub (opțional):** dacă George trimite și link-ul de GitHub evaluatorilor, `handoff_gemini.md` poate fi șters printr-un commit final ca repo-ul să rămână 100% curat.
4. **Securitate:** `.env` (cheia Gemini) NU se urcă niciodată pe GitHub; se copiază doar local pe laptop dacă e nevoie de apeluri live.
