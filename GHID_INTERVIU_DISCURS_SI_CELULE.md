# Ghid Complet de Interviu — Discurs, Explicație Celulă cu Celulă (`00–34`) & Motivația Fiecărei Alegeri

> **Fișier de referință:** `DE_LU_Energy_Forecasting.ipynb` (35 celule: `00` → `34`)
> **Sfat de aur pentru interviu:** Notebook-ul pare „stufos” doar la scroll pentru că este **varianta Standalone** (are toate modulele `src/` incluse în celule de definiții ca să ruleze independent pe orice laptop/Colab). **Structura lui este de fapt foarte simplă: perechi de câte 2 celule** — o celulă lungă cu *definițiile/clasele* (pe care o rezumi în 1–2 propoziții, NU o citești linie cu linie!) și imediat sub ea o celulă scurtă de 10–25 de linii care *rulează și afișează tabelul/graficele*.

---

## Partea 1 — Discursul de Deschidere (Pitch-ul de 2 Minute)

### Varianta în Română (naturală, de Senior DS cu 5+ ani experiență)

> „Am abordat acest test exact ca pe un proiect real dintr-un desk de trading de energie, nu ca pe un exercițiu academic de prezis o coloană cu RMSE mic.
>
> Am ales piața-etalon a Europei, **EPEX SPOT Germania–Luxemburg (2019–2025)** — 61.368 de ore și 76 de variabile — pentru că surprinde toate șocurile pieței moderne: criza gazelor din 2022 (`871 €/MWh`), închiderea definitivă a nuclearului din aprilie 2023 și realitatea de azi din 2025, unde avem simultan **576 de ore cu prețuri negative** la prânz (până la `-250 €/MWh` de la solar) și vârfuri *Dunkelflaute* de **`+583 €/MWh`** seara.
>
> Problema de business este concretă: gestionez achiziția Day-Ahead pentru un furnizor de **1.000 MW** care are și o capacitate flexibilă / baterie de **`±100 MW / 400 MWh`**. În fiecare dimineață la **11:00 CET** — cu o oră înainte de închiderea licitației de la **12:00 CET** — folosind **strict date cunoscute până la ora 10:00 CET din ziua anterioară**, sistemul face 4 lucruri cuplate:
> 1. **Prognozează cererea** cu 4 familii de modele și benzi conformale calibrate (`P10–P90`), reducând eroarea prognozei oficiale ENTSO-E cu **42,5%** (`1.117 MW` vs. `1.944 MW`, *Diebold-Mariano* `p < 0.0001`).
> 2. **Prognozează prețul Day-Ahead** (`12,07 €/MWh` MAE, `-63%` vs. naiv) și detectează orele cu preț `≤ 0 €` (`ROC-AUC = 0.984`) și vârfurile `> 150 €` (`0.986`).
> 3. **Traduce prognozele în bani reali pe tot anul 2025** printr-un optimizator matematic **MILP** pentru baterie și hedging dinamic pe cuantile — generând **`15,30 milioane EUR`** valoare brută, din care **`2,81 milioane EUR/an` reprezintă alpha pur adus de modelele ML** față de o strategie naivă.
> 4. **Integrează un Copilot AI (Gemini)** ancorat strict pe cifrele ML și explicațiile SHAP, verificat determinist de **14 guardrails** de piață EPEX înainte să propună ordine pe blocuri orare.
>
> Ca să îl puteți rula cu un singur click fără foldere externe, am împachetat funcțiile modulare în celulele de definiții, urmate fiecare de o celulă scurtă de execuție — vă propun să parcurgem povestea logic, iar unde doriți detalii de cod intrăm direct în celula respectivă.”

### Varianta scurtă în Engleză (dacă interviul este în engleză)

> *"I approached this test as a real Day-Ahead energy trading decision system rather than a pure `.fit()/.predict()` exercise. I selected the European benchmark market — **EPEX SPOT DE-LU (2019–2025, 61,368 hours × 76 features)** — because it captures the 2022 gas crisis, Germany's April 2023 nuclear phase-out, and 2025's dual extreme of **576 negative-price hours (-€250/MWh)** alongside **+€583/MWh Dunkelflaute peaks**.*
>
> *Every morning at **11:00 CET** before the **12:00 CET Gate Closure**, using strictly data available by **D-1 10:00 CET**, the system couples four engines for a **1,000 MW supplier with a ±100 MW / 400 MWh flexible asset**: (1) a 4-paradigm demand ensemble with Rolling CQR that beats the official ENTSO-E forecast by **42.5%** (`1,117` vs `1,944 MW`), (2) an anchored Day-Ahead price ensemble (`€12.07/MWh` MAE) plus `0.984` ROC-AUC negative-price detection, (3) a **HiGHS MILP** dispatch optimizer and dynamic quantile hedge delivering **€2.81m/year of pure ML forecasting alpha** on out-of-time 2025, and (4) a **guardrailed Gemini AI copilot** translating SHAP drivers into block orders. Since this is a standalone notebook, helper modules are grouped in definition cells followed by concise execution cells."*

---

## Partea 2 — Ghidul Celulă cu Celulă (`Celula 00` → `Celula 34`)

### Blocul 0 — Setup & Configurație (`Celulele 00–03`)
- **Celula 00 (Markdown):** Titlul proiectului și prezentarea problemei de business (furnizor 1.000 MW, cutoff `D-1 10:00 CET`, holdout complet 2025).
- **Celula 01 (Code — Auto-Bootstrap):** Verifică pachetele Python necesare și le instalează doar dacă lipsesc; importă librăriile standard.
  - *Motivație:* „Am vrut ca evaluatorul să poată deschide notebook-ul în Jupyter sau Google Colab și să dea *Run All* fără erori de dependențe lipsă.”
- **Celula 02–03 (Markdown + Code — Config & Constante):** Centralizează toate constantele într-un singur loc (`SEED = 42`, `CUTOFF_HOUR_LOCAL = 10`, `EMBARGO_HOURS = 48`, parametri BESS `±100 MW / 400 MWh / 92%`, failover Gemini `gemini-4-hydrogen` → `gemini-3.5-flash-lite`) + listele de feature-uri și hiperparametrii fixați din CV-ul `2023–2024`.
  - *Motivație:* „Fără numere magice împrăștiate prin cod; hiperparametrii și selecția de feature-uri sunt înghețate din cross-validarea `2023–2024` ca anul `2025` să rămână 100% holdout neatins.”

---

### Blocul 1 & 2 — Date & Curățare Forensică (`Celulele 04–07`)
- **Celula 04–05 (`## 1 · Data`):** Descarcă automat dataset-ul de pe Kaggle (`kagglehub` + fallback HTTPS direct) și încarcă `dataset_de_lu.parquet` (`61.369` rânduri × `76` coloane).
  - *Motivație:* „100% reproductibil fără fișiere locale sau token-uri Kaggle.”
- **Celula 06–07 (`## 2 · Cleaning without peeking`):** Rezolvă cele **6 capcane reale din date** și tipărește tabelul de audit:
  1. **Contractul cauzal pe cele 76 coloane:** separă strict `TARGET_COLS` (2), `EX_ANTE_DA_FORECAST_COLS` (4 — legale la `t`), `WEATHER_COLS` (7) și `STRICT_CUTOFF_ONLY_COLS` (62 — interzise la `t`, inclusiv prețurile din cele 9 țări vecine calculate simultan de algoritmul **EUPHEMIA** la `12:00 CET`!).
  2. **Fus orar & frontieră:** convertește `timestamp_utc` în `Europe/Berlin` și filtrează exact `2019–2025` (`61.368` ore complete; elimină rândul singular de frontieră `2026-01-01 00:00 CET` care avea singurul `NaN` pe meteo).
  3. **NTC (`26,2%` nulls):** nu folosește `dropna()` (ar fi șters un sfert din dataset!); marchează trecerea la *Flow-Based Market Coupling* (`is_fbmc_regime`).
  4. **Gaz & Carbon (`~500` nulls de weekend):** doar `ffill()` cauzal, niciodată interpolare bilaterală (care ar scurge prețul de luni în duminică).
  5. **`load_forecast_mw` (`42` nulls):** imputare strict cauzală cu aceeași oră de acum 7 zile (`shift(168)`).
  6. **Ruptura structurală Nucleară:** marchează exact `2023-04-15 21:00 UTC` când Germania a oprit definitiv reactoarele nucleare (`6,3 GW` baseload dispărut).

---

### Blocul 3 — Feature Engineering & Dovada Anti-Leakage (`Celulele 08–11`)
- **Celula 08–09 (`## 3 · Features`):** Construiește cele `114` feature-uri candidate în 5 grupe fizice + dicționarul `FEATURE_LABELS` (pentru grafice curate, fără `snake_case`):
  1. **Merit-Order:** `residual_load_forecast_mw = load - (solar + wind_on + wind_off)`, penetrare regenerabile, rampe la 1h/3h, extreme zilnice.
  2. **Termodinamică & Combustibili:** `srmc_gas_proxy = gas/0.55 + 0.37*carbon`, interacțiunea `residual_load × srmc_gas` (driverul #1 în SHAP!).
  3. **Meteo fizic:** puterea eoliană la `100m` (`v_100m^3`), `wind_shear`, `HDH/CDH`, inerția termică `EMA 24h/72h`.
  4. **Cuplarea cu 9 țări vecine (strict la `D-1 10:00` / `lag 48h`):** 4 factori regionali ortogonali (West Nuclear `FR/BE`, Nordic `DK1/DK2/SE4`, East `PL/CZ`, Alpine `AT/NL`).
  5. **Corecția bias-ului TSO & Calendar german:** `tso_bias_7d_hour_mean`, `tso_bias_28d_hour_mean` (măsoară cât greșește sistematic ENTSO-E pe ora respectivă!), ancora de preț pe 7 zile, armonice Fourier, sărbători germane și **Brückentage** (zile-punte) + orizont exact în UTC peste DST (`14–37h`, `38h` în ziua de 25h din octombrie).
- **Celula 10–11 (`### Leakage check`):** **Celula-vedetă de engineering!** Ia 5 zile aleatorii din `2024–2025`, suprascrie cu `999.999` absolut toate cele 62 de coloane realizate + țintele după ora `10:00 CET` a zilei `D-1`, re-rulează de la zero curățarea + feature engineering-ul și afișează tabelul care demonstrează **identitate la bit (`Identical = True`)** pe toate cele 114 feature-uri!
  - *Ce spui la interviu:* „Nu mă bazez pe intuiție că nu am leakage — am scris un test distructiv care corupe viitorul și demonstrează matematic că nicio coloană din `X` nu clipește.”

---

### Blocul 4 — Econometrie & EDA Vizuală (`Celulele 12–15`)
- **Celula 12–13 (`## 4 · What drives the price`):** Rulează testele statistice formale (`ADF`, `KPSS`, `STL`, `Ljung-Box`) și definește testul **Diebold-Mariano cu corecție HAC Newey-West** (`bandwidth = 37h` = orizontul maxim).
  - *Motivație:* „Arătăm formal prin `KPSS` că prețul brut are nivel schimbător (`p = 0.01`, staționaritate respinsă), dar după scăderea ancorei mobile de 7 zile devine **staționar (`KPSS p = 0.10`)** — asta justifică matematic descompunerea de preț.”
- **Celula 14–15 (Definiții Plotting + Primele Grafice EDA):** Definește tema unificată (`300 DPI`, paletă colorblind-safe) și afișează graficele EDA (`Fig 1` regimurile `2019–2025`, `Fig 2` curba S Merit-Order cu Spearman `ρ = 0.862`, `Fig 3` Duck Curve & ore negative, `Fig 4` curba U termică + *Brückentage* + bias-ul sistematic ENTSO-E).
  - *Ce spui:* „Aici e definit modulul grafic ca figurile din Notebook să fie identice cu cele din PowerPoint. Observați în `Fig 4b` motivul fizic pentru care batem ENTSO-E: prognoza oficială are un bias sistematic la prânz care a derivat spre `-2 GW` în 2025 din cauza autoconsumului fotovoltaic.”

---

### Blocul 5 — Cutia cu Unelte ML & Validare (`Celulele 16–17`)
- **Celula 16–17 (`## 5 · Modelling toolkit`):** Definește cele **4 paradigme de modele** (`SplineRidge`, `LGBMPoint` / `LGBMQuantile`, `CatPoint`, `DayNet24` — rețea PyTorch Conv1D + Residual MLP care prezice simultan toate 24h ale zilei!), optimizarea exactă a ponderilor convexe de ansamblu (`convex_weights` rezolvat ca LP cu `HiGHS`!) și **Rolling 60-Day CQR** (`[D-61, D-2]` stratificat Peak vs. Off-Peak + proiecție monotonă `np.maximum.accumulate`).
  - *Motivație:* „Fiecare paradigmă are un rol: Ridge extrapolează curat pe trenduri termice, arborii (LightGBM/CatBoost) prind interacțiunile neliniare, iar rețeaua PyTorch pe 24h modelează simultan forma întregii zile. Ponderile de blend sunt optimizate strict pe CV-ul `2023–2024`, iar CQR-ul garantează acoperirea de `80%` fără să atingă datele din `D-1` după-amiază.”

---

### Blocul 6 — Engine 1: Prognoza Cererii (`Celulele 18–20`)
- **Celula 18–19 (Definiția `run_demand_engine`):** Antrenează toate modelele (inclusiv `M1_Pure_Causal_LGBM_No_TSO` fără prognoza TSO), rulează refit trimestrial pe `2025` cu embargo `48h`, calibrează CQR și rulează **Stress-Testul NWP** (adaugă zgomot realist AR(1) de prognoză meteo ECMWF peste vremea observată).
- **Celula 20 (Execuție & Tabel Rezultate):** Afișează rezultatul headline:
  - **Flagship Ensemble:** **`1.117 MW` MAE** vs. **`1.944 MW` ENTSO-E (`-42,5%`, `DM p < 0.0001`)** și `2.639 MW` naiv.
  - **Chiar și fără input TSO (`M1`):** `1.208 MW` (`-37,9%` sub ENTSO-E — relevant pentru portofolii private unde nu există prognoză TSO!).
  - **Calibrare CQR:** acoperire `P10–P90` sare de la `56,7%` (necalibrat) la **`80,2%`**, cu `0` încrucișări.
  - **Robustețe NWP:** doar `-0,04%` diferență sub zgomot meteo realist.

---

### Blocul 7 — Engine 2: Prognoza Prețului & Detectori de Extreme (`Celulele 21–25`)
- **Celula 21–22 (Definiția `run_price_engine` & Clasificatoare):** Combină modele ancorațe pe media de 7 zile (necesară pt. Ridge și PyTorch) cu arbori în nivel (`Level LGBM` / `CatBoost`) + 2 clasificatoare `LightGBM` calibrate **izotonic** pe CV pentru `Price <= 0 €` și `Price > 150 €`.
- **Celula 23 (Execuție & Tabele):**
  - **Preț MAE 2025:** **`12,07 €/MWh`** vs. `32,83 €/MWh` naiv (`-63,2%`, `DM p < 0.0001`); acoperire CQR `81,4%`.
  - **Onestitate științifică:** Blend-ul dă pondere `0.58` la `Level_LGBM`, `0.16` la `Anchored_24h_Net`, `0.12` la `Spline_Ridge`, `0.09` la `Level_CatBoost` — arătând transparent că arborii se descurcă bine și în nivel, dar combinația bate orice model individual pe toate metricile!
  - **Clasificatoare:** **`ROC-AUC = 0.984`** (`PR-AUC = 0.853`, `Brier = 0.022`) pe cele `654` ore `≤ 0 €` și **`ROC-AUC = 0.986`** pe vârfurile `> 150 €`.
- **Celula 24–25 (Grafice):** Afișează `Fig 7` (benchmark + fan chart cerere + calibrare), `Fig 8` (fan charts preț pe săptămâna `-250 €` și săptămâna `+583 €`) și `Fig 9` (`PR / ROC / Reliability` pt. prețuri negative).

---

### Blocul 8 — Engine 3: Bani Reali — MILP & Hedging (`Celulele 26–28`)
- **Celula 26–27 (`## 8 · From forecasts to money`):**
  - **Pilonul 1 (`solve_daily_dispatch` — `scipy.optimize.milp`):** Optimizează zilnic bateria `±100 MW / 400 MWh` (`η = 92%`, `SoC_24 = SoC_0 = 200 MWh`) cu **variabilă binară `u_h`** ca să interzică încărcarea și descărcarea simultană la prețuri negative (un bug clasic al LP-ului simplu!). Decontarea se face **100% pe prețurile reale EPEX SPOT din 2025**. Semnalul de dispecerizare (`P50` vs. mix de cuantile) este ales strict pe validarea `Sep–Dec 2024`.
  - **Pilonul 2 (`run_pillar2` — Newsvendor Hedging):** În loc să liciteze mereu mediana `P50`, licitează cuantila dinamică $\tau^* = \text{clip}(c_u / (c_u + c_o), 0.15, 0.85)$ — cumpără mai mult (`P75–P85`) când e risc de *scarcity* și mai puțin (`P15–P25`) când e risc de preț negativ.
  - **Risc statistic:** *Circular 7-day Block Bootstrap* (`B = 2.000` de ani re-eșantionați în blocuri de 7 zile ca să păstreze autocorelația) + `VaR/CVaR 95%`.
- **Celula 28 (Execuție, Tabele P&L & Grafice `Fig 10–11`):**
  - **Valoare totală 2025:** **`€15,30m`** (`€13,81m` Pilon 1 + `€1,48m` Pilon 2).
  - **Alpha-ul pur al ML:** **`€2,81m/an`** = **`+€1,33m`** peste același MILP rulat pe preț naiv `D-7` (`97,1%` Oracle capture vs. `87,7%` naiv) + **`+€1,48m`** economii de hedging (care taie și **`CVaR95` zilnic cu `-43,7%`**!).
  - **Senzitivitate la uzura bateriei LFP (`0,5 / 5 / 10 €/MWh`):** chiar și la `10 €/MWh` uzură pe picior (`20 €/MWh` round-trip!), bateria rămâne profitabilă cu **`€9,77m` net** și alpha-ul ML chiar **crește** la `+€1,45m`!

---

### Blocul 9 — Explainability SHAP & Diagnostic de Erori (`Celulele 29–30`)
- **Celula 29–30 (`## 9 · Why the model says what it says`):** Calculează **TreeSHAP ponderat pe blend** (reconstruiește exact predicția arborilor cu eroare `0.0000 €/MWh` pe toate `8.760` ore!), generează `Fig 12` (Global Beeswarm + curba S Merit-Order), `Fig 13` (Waterfalls locale pe `-250 €` vs. `+583 €`) și `Fig 14` (Heatmap `Month × Hour` + Stress-Testul NWP `-0,04% / +0,40%`).
  - *Ce spui:* „SHAP nu e pus de decor — confirmă că modelul a învățat fizica reală a pieței (curba S convexă a sarcinii reziduale × SRMC gaz), iar heatmap-ul ne arată onest unde mai greșim: rampele de apus din toamnă/iarnă.”

---

### Blocul 10 & Concluzii — Gemini 4 Trading Copilot (`Celulele 31–34`)
- **Celula 31–32 (`## 10 · Gemini 4 trading copilot`):**
  1. Construiește un pachet JSON strict (`DayTradingContextPacket`) cu prognozele, SHAP și planul MILP — LLM-ul nu inventează cifre.
  2. Apelează **`gemini-decision-1`** (`v1beta`, `0` output tokens) pentru scoruri calibrate de risc și regim.
  3. Apelează **`gemini-4-hydrogen`** cu failover automat pe **`gemini-3.5-flash-lite`** (reziliență la `429/503` în producție!) pentru un JSON strict Pydantic (`ProcurementAdvisoryMemo`).
  4. Rulează **14 guardrails deterministe** (limite EPEX `[-500, +4000] €/MWh`, limite putere/energie `SoC`, interdicția de a plafona ieftin un hedge de scarcity — *no scarcity curtailment trap*, zero `snake_case` în proză). Dacă un draft pică un guardrail, trimite feedback și reîncearcă; dacă tot pică, comută pe șablonul determinist.
- **Celula 33 (Execuție & Rezultate Live):** Afișează tabelul cu cele 4 zile-reper din 2025 (**`Live Gemini`, `14/14 passed` pe toate 4**) + memo-ul complet și ordinele pe blocuri orare pentru criza *Dunkelflaute* din `20 Ianuarie 2025` (toate blocurile cu limită de `4.000 €/MWh` ca sarcina fermă a clienților să nu fie niciodată tăiată!).
- **Celula 34 (`## Conclusions`):** Sinteza executivă + pașii următori pentru producție (GCP BigQuery → Cloud Run `10:45 CET` → Dash/Power BI `11:05 CET`, Intraday `SIDC/XBID`, trecere la 15 min MTU).

---

## Partea 3 — „De ce ai ales X?” (Răspunsuri-Fulger pentru Cele 10 Întrebări Grele)

| Întrebarea Evaluatorului | Răspunsul tău de Senior DS (1–2 fraze) |
| :--- | :--- |
| **1. De ce nu ai folosit `lag_24h` sau prețurile din Franța/Olanda la ora `t`?** | „Pentru că licitația Day-Ahead se închide la `12:00 CET` în ziua `D-1`, iar algoritmul EUPHEMIA calculează prețurile din toate țările simultan la `12:00`. La ora `11:00` nu cunoști nici `D-1 15:00` (`lag_24h` pt. `D 15:00`), nici prețul din Franța la ora `t` — ambele ar fi *data leakage*.” |
| **2. De ce 4 modele diferite și nu doar LightGBM?** | „Fiecare acoperă slăbiciunea celuilalt: arborii nu extrapolează bine trenduri liniare (unde `Spline Ridge` e stabil), iar rețeaua `PyTorch` pe 24h vede simultan toată forma zilei. Blend-ul optimizat pe CV bate fiecare membru individual pe toate metricile.” |
| **3. De ce `Rolling CQR` pe `[D-61, D-2]`?** | „Cuantilele brute ale arborilor au fost sub-calibrate (`56,7%` în loc de `80%`). Fereastra mobilă de 60 de zile adaptează banda la volatilitatea sezonieră și aduce acoperirea exact la `80,2%`, iar oprirea la `D-2` garantează că nu atingem orele nerealizate din după-amiaza lui `D-1`.” |
| **4. De ce ai folosit MILP binar și nu un LP simplu la baterie?** | „La prețuri negative (`-250 €/MWh`), un LP simplu *trișează*: încarcă și descarcă simultan `100 MW` în aceeași oră ca să ardă energie pe pierderea de eficiență de `8%` și să încaseze bani gratis — fizic imposibil pentru o baterie! Variabila binară `u_h` elimină complet acest artefact.” |
| **5. Nu e prea mare câștigul de `€15,30m`? Cât e meritul ML?** | „Exact de aceea am raportat separat **baseline-ul naiv `D-7` pe aceeași baterie (`€12,49m`)**! Valoarea intrinsecă a activului e `€12,49m`, iar **alpha-ul pur al prognozelor noastre ML este `+€1,33m` pe baterie + `+€1,48m` pe hedging = `€2,81m/an`**.” |
| **6. De ce `limit_price_cap = 4.000 €/MWh` pe blocurile de scarcity?** | „Pentru că sarcina clienților unui furnizor este inelastică — trebuie cumpărată obligatoriu. Dacă pui un plafon mic (ex. la `P90`) într-o zi de *Dunkelflaute*, ordinul nu se execută exact când prețul explodează și ajungi *short* pe piața de echilibrare (`reBAP`), unde pierzi mult mai mult.” |
| **7. De ce ai folosit `gemini-3.5-flash-lite` și nu `gemini-4-hydrogen`?** | „Arhitectura are `gemini-4-hydrogen` ca model primar cu failover automat pe `gemini-3.5-flash-lite` când primarul dă `429/503` — exact cum faci în producție ca să nu ratezi Gate Closure-ul de la `12:00 CET`. În plus, fiecare draft trece prin aceleași **14 guardrails deterministe**.” |
| **8. De ce `Circular 7-day Block Bootstrap` și nu un t-test simplu?** | „Erorile și profiturile orare/zilnice pe energie sunt autocorelate (valurile de frig sau caniculă durează zile întregi). Un t-test i.i.d. subestimează varianța; blocurile circulare de 7 zile păstrează structura săptămânală.” |
| **9. Vremea din dataset e ERA5 (observată), nu prognoză meteo reală — nu falsifică rezultatul?** | „Am testat explicit asta prin **Stress-Testul NWP**: am injectat zgomot AR(1) realist de prognoză ECMWF (`±1,2°C`, `±2 km/h` vânt la 100m, `±12%` radiație) și eroarea s-a mișcat cu doar `-0,04%` pe cerere și `+0,40%` pe preț, deoarece prognozele oficiale de vânt/solar ENTSO-E din dataset sunt deja prognoze Day-Ahead reale.” |
| **10. Piața merge la 15 minute, nu la oră!** | „Dataset-ul Kaggle e la rezoluție orară, dar arhitectura scalează identic de la 24 la 96 de sferturi de oră/zi (același `LightGBM + CQR` și `HiGHS MILP`), ba chiar pe 15 minute bateria capturează arbitraj suplimentar pe rampele intra-orare.” |
