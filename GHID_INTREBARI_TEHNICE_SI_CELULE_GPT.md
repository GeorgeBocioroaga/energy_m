# Ghid de interviu: întrebări tehnice și rolul fiecărei celule

**Fișier explicat:** `final_versiune_gpt/DE_LU_Energy_Forecasting.ipynb` (35 de celule, numerotate 00–34).
**Toate cifrele** de mai jos sunt luate din output-urile acestui notebook sau din codul lui.

Partea 1 explică fiecare celulă. Partea 2 conține întrebările probabile, cu răspunsuri scurte pe care le poți spune cu voce tare. Partea 3 conține întrebările incomode, cu răspunsuri oneste.

---

## Cum citești notebook-ul (spune asta la început)

Notebook-ul este „standalone”: conține tot codul din `src/`, ca să ruleze singur pe orice laptop. De aceea pare lung. Structura e simplă: o celulă **markdown** explică pasul, o celulă **lungă** definește funcțiile, iar o celulă **scurtă** le rulează și afișează rezultatul. La interviu rezumi celulele lungi într-o frază și arăți rezultatele din cele scurte.

Rularea completă durează aproximativ 15 minute pe un CPU de laptop.

---

# Partea 1 · Rolul fiecărei celule

### Celula 00 · Markdown · Titlu și rezumat
Prezintă problema: un furnizor de 1.000 MW prognozează cererea și prețul orar pentru ziua următoare. Conține tabelul cu rezultatele din 2025 și instrucțiunile de rulare (dataset local sau descărcare de pe Kaggle; cheie Gemini opțională).
**Ce spui:** „Problema e una de business: cât cumpăr mâine și cum operez bateria. Prognoza e un mijloc, nu scopul.”

### Celula 01 · Cod · Mediul de lucru
- Documentează versiunile testate (Python 3.12, pandas 3.1, LightGBM 4.7, CatBoost 1.2, torch 2.16, google-genai 3.11 etc.).
- Instalează doar pachetele care lipsesc.
- Face toate importurile și definește două funcții mici de formatare (`_num`, `pval`).
- **Output:** `Python 3.12.16 | pandas 3.1.2 | numpy 2.5.5`.

### Celula 02 · Markdown
O singură idee: hiperparametrii și listele de variabile au fost alese pe fold-urile 2023–2024. Nimic nu se reglează pe 2025.

### Celula 03 · Cod · Configurația
- Constantele proiectului:
  - `SEED = 42`;
  - ora-limită D-1 10:00 Berlin;
  - embargo 48 h;
  - fereastra CQR de 60 de zile;
  - grila de cuantile (0,10 … 0,90);
  - anul de test 2025;
  - timpul de înjumătățire al ponderilor de recență, 2,5 ani.
- Parametrii bateriei (`FlexAsset`): ±100 MW, 400 MWh, randament dus-întors 92%, SoC de start 200 MWh, uzură €0,5/MWh.
- Limitele EPEX: −500 și +4.000 €/MWh.
- Modelele Gemini și ordinea de failover.
- `TUNED_PARAMS`: hiperparametrii LightGBM găsiți cu Optuna, fixați aici.
- `SELECTED_FEATURES`: 80 de variabile pentru cerere și 114 pentru preț.
- **Output:** `demand features: 80 | price features: 114`.

### Celula 04 · Markdown · Datele
Datasetul Kaggle are 76 de coloane orare: consum și prognoza TSO, prognoze eoliene și solare, producție pe combustibil, prețuri vecine, fluxuri transfrontaliere, NTC, gaz, carbon și vreme ERA5.

### Celula 05 · Cod · Încărcarea datelor
- Caută `dataset_de_lu.parquet` local. Dacă nu îl găsește, îl descarcă prin `kagglehub` sau HTTPS.
- Verifică că are 76 de coloane și cel puțin 61.369 de rânduri.
- **Output:** `61,369 hourly rows x 76 columns, 2018-12-31 23:00 to 2025-12-31 23:00 UTC`.

### Celula 06 · Markdown · Curățare fără a „trage cu ochiul”
Explică regula principală (D1): la 10:00 în D-1, desk-ul cunoaște datele realizate doar până la acea oră.

### Celula 07 · Cod · Curățarea (funcția `sanitize`)
- Împarte cele 75 de coloane de date în grupuri: ținte, prognoze ex-ante, vreme și 62 de coloane „strict la cutoff”.
- Adaugă indexul de timp (UTC, Berlin, data livrării, ora locală).
- Aplică regulile D1–D6 (detalii în Partea 2, secțiunea A).
- Construiește tabelul cu anomaliile.
- **Output:** `Clean frame: 61,368 complete local hours` și tabelul D1–D6.

### Celula 08 · Markdown · Variabilele
Variabilele urmează fizica „merit order”: sarcina reziduală, costul marginal al gazului, rampele regenerabilelor, confortul termic, sărbătorile.

### Celula 09 · Cod · Feature store (`build_features`)
Construiește cele 114 variabile candidate, în cinci familii:
1. **Merit order:** sarcina reziduală = prognoza de consum − (vânt + soare), ponderi ale regenerabilelor, rampe pe 1 h și 3 h, min/max/medie zilnică.
2. **Statistici la cutoff:** preț, consum, gaz, carbon, producție și importuri, citite doar la D-1 10:00.
3. **Costuri de centrală:** SRMC gaz = gaz/0,55 + 0,37 × carbon; SRMC cărbune = 0,95 × carbon; interacțiunea sarcină reziduală × SRMC.
4. **Fizica vremii:** viteza vântului la cub, forfecarea vântului, grade-zile de încălzire/răcire, medii exponențiale ale temperaturii.
5. **Lag-uri și calendar:**
   - lag-uri de 48/72/168/336 h;
   - eroarea istorică a TSO-ului (bias);
   - patru „spread-uri” regionale cu lag de 48 h;
   - termeni Fourier pentru zi, săptămână și an;
   - sărbători germane, zile-punte (Brückentag), perioada de Crăciun;
   - orizontul de prognoză în ore UTC.

Mai definește lista `TSO_DERIVED` (pentru modelul fără prognoza TSO) și testul de stres meteo `perturb_weather_nwp`.
**Output:** `Feature store: 61,368 rows, 114 candidate features`.

### Celula 10 · Markdown
Ce acoperă testul de cutoff și ce nu acoperă: nu poate verifica momentul la care au fost publicate prognozele meteo și TSO. Menționează și completarea înapoi (backfill) a primelor 25 de ore de carbon și 30 de ore de gaz din 2019.

### Celula 11 · Cod · Testul anti-leakage
- Alege 5 zile aleatoare.
- Pentru fiecare zi, înlocuiește cu 999.999 tot ce s-a observat după cutoff (cele 62 de coloane plus ambele ținte).
- Reconstruiește variabilele de la zero și verifică că sunt **identice bit cu bit**.
- **Output:** 5 zile × 24 ore × 114 variabile, toate `Identical = True`.
**Ce spui:** „Nu afirm că nu am leakage, îl testez: corup viitorul și arăt că variabilele nu se schimbă.”

### Celula 12 · Markdown · Ce determină prețul
Explică dezacordul ADF/KPSS și de ce se folosește testul Diebold-Mariano cu fereastra Newey-West de 37 de ore.

### Celula 13 · Cod · Econometrie și validare
- Testele de staționaritate ADF și KPSS, descompunerea STL, ACF/PACF, Ljung-Box.
- Testul Diebold-Mariano cu varianță HAC (Newey-West).
- **Infrastructura de validare:**
  - 5 fold-uri walk-forward între iulie 2023 și decembrie 2024;
  - embargo de 48 h;
  - ponderi de recență;
  - 4 reantrenări trimestriale în 2025.
- **Output:**
  - Pearson 0,835 și Spearman 0,862 între sarcina reziduală și preț (2023–2025);
  - tabelul ADF/KPSS.

### Celula 14 · Markdown
Graficele folosesc același modul de desen ca deck-ul.

### Celula 15 · Cod · Modulul de grafice
Definește toate cele 14 figuri (`fig01`–`fig14`) și stilul lor. Desenează primele trei: regimurile de piață 2019–2025, curba merit order (S) și econometria (STL/staționaritate).

### Celula 16 · Markdown · Trusa de modelare
Rezumă piesele comune: segmente walk-forward, LightGBM/CatBoost/spline-ridge, rețeaua neuronală pe 24 h, ansamblul convex și cuantilele conformale.

### Celula 17 · Cod · Modelele și uneltele comune
- **Învățători (learners):**
  - `LGBMPoint`, `LGBMQuantile`;
  - `CatPoint` (CatBoost cu MAE);
  - `SplineRidge` (B-splines cubice + RidgeCV);
  - `DayNet24` (rețea PyTorch care prezice cele 24 de ore ale unei zile deodată).
- `run_segments`: antrenează câte un model pe fiecare fold și prezice pe validarea lui.
- `tune_lgbm_optuna`: căutarea de hiperparametri.
- `convex_weights`: ponderile ansamblului, rezolvate exact ca program liniar.
- `rolling_cqr`: calibrarea conformală pe o fereastră mobilă de 60 de zile.
- Metricile `point_metrics` și `interval_metrics`.
- Nu are output.

### Celula 18 · Markdown · Cererea
Modelele învață **eroarea prognozei TSO**, nu consumul direct. Explică reantrenările trimestriale și golul de 47 h din aprilie (trecerea la ora de vară).

### Celula 19 · Cod · Motorul de cerere (`run_demand_engine`)
- **Benchmark-uri:** naiv D-7 (aceeași oră de acum o săptămână) și prognoza oficială ENTSO-E.
- **Modele:**
  - M1: LightGBM fără variabile TSO;
  - M2: Spline-Ridge;
  - M3: rețeaua pe 24 h;
  - LightGBM cu parametri Optuna;
  - CatBoost.
- **Ansamblul M4:** ponderi convexe pe predicțiile out-of-fold.
- **Cuantile:** LightGBM quantile centrat pe ansamblu, apoi calibrare CQR.
- **Metrici:** MAE, RMSE, MAPE și testele Diebold-Mariano.
- **Testul de stres meteo:** zgomot de tip prognoză NWP pe 24–36 h.

### Celula 20 · Cod · Rulează cererea și afișează clasamentul
- **Output:**
  - −42,5% MAE față de ENTSO-E, DM p < 0,0001;
  - acoperirea P10–P90 crește de la 56,7% la 80,2% după CQR;
  - clasamentul: ansamblu 1.117 MW, ENTSO-E 1.944 MW, naiv 2.639 MW.

### Celula 21 · Markdown · Prețul
Șase membri combinați cu ponderi out-of-fold, plus clasificatori calibrați izotonic pentru preț ≤ 0 și preț > €150.

### Celula 22 · Cod · Motorul de preț (`run_price_engine`)
- **Țintă:** prețul minus „ancora” pe 7 zile, adică media prețurilor cunoscute la cutoff.
- **Membri:**
  - Ridge, LightGBM și CatBoost pe țintă ancorată;
  - LightGBM și CatBoost pe nivelul prețului (fără ancoră);
  - rețeaua pe 24 h.
- **Ansamblul M5:** ponderi convexe.
- **Cuantile:** CQR, ca la cerere.
- **Clasificatori:** LightGBM + calibrare izotonică, cu prag F1 ales pe OOF.
- **Metrici pe regimuri:** ore negative, vârfuri, ore normale.
- **Testul de stres meteo.**

### Celula 23 · Cod · Rulează prețul și afișează rezultatele
- **Output:**
  - clasamentul: ansamblu €12,07, LightGBM fără ancoră €12,13, naiv €32,83;
  - ponderile ansamblului (LightGBM pe nivel 0,58, rețea 0,16, Ridge 0,12, CatBoost pe nivel 0,09, LightGBM ancorat 0,03, CatBoost ancorat 0,02);
  - clasificatorii: ROC-AUC 0,984 și 0,986, Brier 0,022 față de 0,069 (climatologie);
  - nota despre ancorare, cu DM p = 0,49 față de cel mai bun model individual.

### Celula 24 · Markdown
Graficele de tip fan și de calibrare folosesc tot anul 2025, cu 10 intervale de probabilitate.

### Celula 25 · Cod · Grafice de prognoză
- Unește predicțiile de cerere și preț (8.760 de ore, verificat cu `assert`).
- Desenează: curba „rață” și orele negative, benzile de cerere CQR, cuantilele de preț, curba ROC și calibrarea.

### Celula 26 · Markdown · De la prognoză la bani
Explică optimizarea bateriei (MILP), hedge-ul newsvendor, bootstrap-ul și cele două comparații (D-7 pentru baterie, P50 pentru volum).

### Celula 27 · Cod · Motorul financiar
- `solve_daily_dispatch`: MILP-ul zilnic al bateriei.
- `dispatch_signals`: trei semnale candidate (P50, mix 0,2/0,6/0,2, media grilei).
- `settle_year`: planifică pe prognoză și decontează pe prețul real.
- `run_pillar1`: alege semnalul pe septembrie–decembrie 2024, apoi calculează oracolul (cunoaștere perfectă) și desk-ul naiv D-7.
- `unit_costs` și `realised_penalty`: modelul costului de dezechilibru.
- `run_pillar2`: hedge-ul pe cuantile.
- `sensitivity_matrix`, `block_bootstrap_annual`, `var_cvar`.

### Celula 28 · Cod · Rulează partea financiară
- **Output:**
  - semnalul ales: P50;
  - captura față de oracol: 97,1% (naiv 87,7%);
  - tabelul de valoare: €13,81m brut, D-7 €12,49m, alpha €1,33m, hedge €1,48m, total €15,30m, alpha total €2,81m, cu intervale bootstrap;
  - tabelul de uzură: la €10/MWh pe sens, €9,77m net și 394 de cicluri;
  - figurile 10 și 11.

### Celula 29 · Markdown · De ce spune modelul ce spune
TreeSHAP pe fiecare membru-arbore, ponderat cu greutatea lui în ansamblu.

### Celula 30 · Cod · Explicabilitate
- `shap_ensemble`: SHAP exact pentru LightGBM și CatBoost, ponderat. Ridge și rețeaua intră ca un singur termen.
- Verifică reconstrucția: suma contribuțiilor = prognoza ansamblului (eroare 0,0000 €/MWh).
- Calculează exemple „waterfall” pentru ora cu prețul minim (11 mai 2025) și ora cu prețul maxim (20 ianuarie 2025).
- Calculează harta erorilor pe oră și lună.
- **Output:** figurile 12, 13 și 14.

### Celula 31 · Markdown · Copilotul Gemini
Explică fluxul: `gemini-decision-1` (poarta de risc), apoi `gemini-4-hydrogen` (memo-ul), cu `gemini-3.5-flash-lite` ca rezervă. Arată ce verifică regulile.

### Celula 32 · Cod · Integrarea Gemini
- **Scheme Pydantic:** pachetul de context zilnic și memo-ul, cu 5 blocuri de ordine.
- **Variante deterministe:** poarta de risc și memo-ul.
- `verify_trading_memo_guardrails`: **14 verificări** în această versiune.
- **Apelurile API:** failover, retry și feedback către model când o verificare pică.
- **Utilitare:** alegerea celor 4 zile reprezentative și încărcarea cheii din `.env`, fără a o afișa.

### Celula 33 · Cod · Rulează copilotul
- Pentru fiecare dintre cele 4 zile construiește pachetul și cere memo-ul (cel mult 3 încercări la erori 503).
- **Output:**
  - tabelul celor 4 zile: toate „Live Gemini”, scrise de flash-lite, 14/14 verificări trecute;
  - memo-ul pentru Dunkelflaute;
  - ordinele pe blocuri.

### Celula 34 · Markdown · Concluzii
Patru concluzii și pașii următori: re-optimizare intraday pe SIDC, curbe de ofertă în mai mulți pași, prognoze meteo de ansamblu ECMWF.

---

# Partea 2 · Întrebări tehnice probabile și răspunsuri

## A. Curățarea datelor și valorile lipsă (null)

**1. Ce probleme ai găsit în date și cum le-ai tratat?**
Am găsit șase probleme (D1–D6), toate în celula 07:

| # | Problema | Tratament |
|---|---|---|
| D1 | 62 de coloane realizate sau cuplate (producție, fluxuri, prețuri vecine, NTC, gaz, carbon) nu sunt cunoscute în dimineața D-1 | se citesc **doar** prin funcția de cutoff, la D-1 10:00 |
| D2 | un rând UTC (31.12.2025 23:00) e de fapt 1 ianuarie 2026 ora locală | eliminat (rămân 61.368 de rânduri) |
| D3 | NTC lipsesc după trecerea la flow-based market coupling (până la 26,2% la DK2 și 23,0% la NL) | **nu șterg rânduri**; adaug indicatorul `is_fbmc_regime` |
| D4 | gaz și carbon lipsesc în weekend și sărbători (976 de valori) | forward-fill, adică ultimul preț de tranzacționare |
| D5 | 42 de ore fără prognoza TSO de consum | completez cu valoarea de acum 168 h (D-7) și păstrez indicatorul `is_tso_forecast_missing` |
| D6 | ieșirea din nuclear, 15 aprilie 2023 | indicator `post_nuclear_phaseout`; fold-urile de validare încep după |

**2. Cum tratezi null-urile, concret?**
Regula de bază e **cauzalitatea**: folosesc doar forward-fill sau valori din trecut, nu interpolare care se uită înainte.
- **Vremea:** o singură oră lipsă la început (1 ian. 2019, 00:00). Forward-fill, apoi un singur backfill de o oră.
- **Gaz și carbon:** forward-fill. Excepția documentată sunt primele 25 de ore de carbon și 30 de ore de gaz din 2019, completate înapoi, pentru că nu există o valoare anterioară. Aceste ore cad oricum înainte de începutul antrenării (15 ian. 2019).
- **Goluri izolate:** 4 coloane de producție și flux au câte o oră lipsă; le completez cu forward-fill.
- **Țintele** (consumul și prețul) nu au nicio valoare lipsă.
- **Duplicate de timestamp:** zero.

**3. De ce nu ai făcut pur și simplu `dropna()`?**
Pentru coloanele NTC, `dropna()` ar fi șters un sfert din date, exact perioada recentă, cea mai relevantă. Lipsa e informativă: marchează schimbarea regimului de piață. Așa că o transform în variabilă (`is_fbmc_regime`).

**4. Ce faci cu null-urile care apar la construirea variabilelor (lag-uri)?**
- Lag-urile de 336 h sunt goale în primele 14 zile. De aceea antrenarea începe pe 15 ian. 2019 (`TRAIN_START`).
- Pentru restul, fiecare model are tratamentul lui:
  - LightGBM și CatBoost tratează NaN nativ;
  - Spline-Ridge folosește `SimpleImputer(median)`;
  - rețeaua neuronală standardizează datele și pune 0 în loc de NaN, adică media.

**5. Ai eliminat outlierii (prețurile negative, vârful de 936 €/MWh)?**
Nu. Sunt evenimente reale de piață și exact cele care costă bani. În schimb:
- folosesc funcții de pierdere robuste (MAE/L1 și Huber), mai puțin sensibile la extreme decât MSE;
- am clasificatori separați pentru preț ≤ 0 și > €150;
- raportez MAE pe regimuri: €13,3 la orele negative, €34,2 la vârfuri, €10,1 la orele normale.

**6. Cum ai tratat fusul orar și schimbarea orei (DST)?**
- Lucrez în UTC pentru calcule și în ora Berlinului pentru calendar.
- Zilele de schimbare a orei au 23 sau 25 de ore. Rețeaua pe 24 h are 25 de poziții și o mască de validitate.
- Orizontul de prognoză se măsoară în ore UTC reale, nu ca „14 + ora locală”. Altfel, cele două ore 02:00 din octombrie ar primi același orizont.

## B. Leakage (scurgerea de informație din viitor)

**7. Cum garantezi că nu folosești date din viitor?**
Trei mecanisme:
1. **Contractul de coloane.** Cele 62 de coloane „strict la cutoff” sunt accesibile doar prin `lookup_at_or_before_cutoff`, care întoarce valoarea de la D-1 10:00.
2. **Lag-uri sigure.** Lag-urile țintelor sunt de minimum 48 h. Ora cea mai îndepărtată prezisă e la 37–38 h după cutoff.
3. **Testul de corupere.** În celula 11 înlocuiesc viitorul cu 999.999 pe 5 zile și verific că cele 114 variabile rămân identice.

**8. De ce ora-limită D-1 10:00?**
Licitația day-ahead EPEX/SDAC se închide la 12:00 în ziua D-1. Am lăsat două ore pentru pregătirea și trimiterea ofertei.

**9. Folosești vremea ERA5, care e o reanaliză (vremea reală). Nu e asta leakage?**
E o întrebare corectă. ERA5 e o aproximare a prognozei meteo pe care un desk o are la 10:00. Am testat sensibilitatea cu `perturb_weather_nwp`: am adăugat zgomot de tip prognoză NWP pe 24–36 h (de exemplu ±1,2 °C la temperatură, ±12% la radiația solară).
- MAE la cerere practic nu se schimbă (−0,04%).
- MAE la preț crește cu 0,4%.

Concluzia: rezultatele nu depind de vremea „perfectă”. Notebook-ul spune deschis că nu poate verifica momentul publicării prognozelor.

## C. Variabile (feature engineering)

**10. Care sunt cele mai importante variabile și de ce?**
- **Preț** (SHAP): interacțiunea sarcină reziduală × SRMC gaz, sarcina reziduală, prețul mediu pe aceeași oră din ultimele 7 zile, gradul de penetrare a regenerabilelor.
  - Logica e cea a merit order: sarcina reziduală decide ce centrală e marginală, iar costul gazului decide cât cere ea.
- **Cerere** (SHAP): eroarea istorică a TSO-ului (medii pe 7 și 28 de zile, valoarea la cutoff), prognoza vs. aceeași oră de acum o săptămână, temperatura.
  - Modelul corectează în principal **erorile sistematice** ale prognozei oficiale.

**11. Ce este sarcina reziduală și de ce contează?**
Este consumul minus producția eoliană și solară prognozată, adică partea de cerere pe care trebuie să o acopere centralele termice. Corelația cu prețul în 2023–2025: Pearson 0,835, Spearman 0,862.

**12. Cum ai construit SRMC (costul marginal pe termen scurt)?**
- Gaz: preț gaz / 0,55 (randament) + 0,37 t CO₂/MWh × preț carbon.
- Lignit/cărbune: 0,95 × preț carbon.
Sunt aproximări de inginerie. Rolul lor e să dea modelului ordinea corectă a costurilor.

**13. De ce termeni Fourier și nu doar „ora” și „luna”?**
Sin/cos fac ciclul continuu: ora 23 e lângă ora 0, decembrie e lângă ianuarie. Am folosit armonici pentru zi (3), săptămână (2) și an (2). Modelele liniare și rețeaua au nevoie de ele. Arborii folosesc și variabilele brute.

**14. De ce zilele-punte (Brückentag)?**
În Germania, o zi lucrătoare între o sărbătoare și weekend are consum mult redus. Variabila `is_brueckentag` e printre primele 10 la cerere.

## D. Selecția variabilelor

**15. Cum ai ales variabilele?**
Prin trei etape, pe fold-urile walk-forward:
1. **Clustering Spearman** pe prețurile celor 9 zone vecine. Le-am grupat în 4 factori regionali (vest-nuclear, nordic, est, alpin+NL) ca să evit variabile redundante.
2. **Filtrul cu zgomot (shadow features).** Adaug 3 coloane de zgomot gaussian. Calculez importanța prin permutare out-of-fold și păstrez doar variabilele mai importante decât cel mai bun zgomot. Au rămas 80 din 114 la ambele ținte.
3. **Ablație.** Compar eroarea de CV pentru top 10, top 20, cele 80 selectate și toate 114.

**16. De ce 80 de variabile la cerere, dar toate 114 la preț?**
Ablația a decis:
- **Cerere:** 80 de variabile dau MAE 1.185, față de 1.194 cu toate 114.
- **Preț:** toate 114 dau 15,22, față de 15,43 cu 80. Zgomotul nu bate variabilele, dar setul complet tot e puțin mai bun.

Am urmat datele, nu o regulă fixă.

## E. Modelele alese și motivele

**17. Ce modele ai folosit?**
- **Benchmark-uri:** naiv D-7 și, la cerere, prognoza oficială ENTSO-E.
- **Spline-Ridge:** benchmark econometric interpretabil. Spline-uri cubice pe temperatură, oră și sarcina reziduală prind relații neliniare, gen forma de U a consumului față de temperatură.
- **LightGBM:** gradient boosting rapid, prinde interacțiuni, tratează NaN nativ.
- **CatBoost:** boosting cu arbori simetrici, mai stabil, o a doua „opinie” de tip arbore.
- **DayNet24 (PyTorch):** prezice toată ziua deodată (24 de ore), cu Conv1d + bloc rezidual MLP. Prinde forma zilei.
- **Ansamblul:** combinația lor.

**18. De ce un ansamblu și cum se aleg ponderile?**
Modelele greșesc diferit, iar combinația reduce eroarea. Ponderile minimizează MAE pe predicțiile out-of-fold din 2023–2024, cu ponderi ≥ 0 și suma 1. Problema se rezolvă **exact ca program liniar** (HiGHS), nu prin încercări.
- Cerere: Ridge 0,36, LightGBM 0,44, rețea 0,20, CatBoost 0.
- Preț: LightGBM pe nivel 0,58, rețea 0,16, Ridge 0,12, alții 0,02–0,09.

**19. De ce modelul de cerere învață eroarea TSO și nu consumul direct?**
Prognoza TSO e deja bună (MAPE 3,7%). E mai ușor să înveți corecția ei sistematică decât să reconstruiești consumul de la zero. Ținta (consum − prognoza TSO) e și mai stabilă statistic. Am verificat cu M1, un LightGBM fără nicio variabilă TSO: 1.208 MW, față de 1.117 MW pentru ansamblu.

**20. Ce e „ancora” la preț și de ce?**
Ancora e media prețurilor din ultimele 7 zile cunoscute la cutoff. Prețul brut nu e staționar: KPSS respinge staționaritatea, nivelul sare între regimuri (2022 vs. 2024). Diferența preț − ancoră trece ambele teste (KPSS p = 0,10). Ridge și rețeaua au nevoie de o țintă staționară.

Arborii s-au descurcat bine și pe nivel, așa că ansamblul folosește ambele variante. Ponderile out-of-fold decid.

**21. De ce nu ARIMA, Prophet sau un Transformer (TFT)?**
- **ARIMA/SARIMA:** modelează o singură serie și nu integrează ușor 100+ variabile exogene. Nu tratează bine regimurile cu prețuri negative.
- **Prophet:** e făcut pentru sezonalitate de business, nu pentru dinamica merit order.
- **Transformere (TFT):** au nevoie de mult mai multe date și resurse. Cu ~50.000 de ore de antrenare, boosting-ul pe variabile bine construite e de obicei la fel de bun sau mai bun și mult mai ieftin. Am inclus totuși o rețea neuronală, ca să am un membru de tip deep learning.

**22. Cum prezici probabilitatea de preț negativ?**
- Clasificator LightGBM, calibrat izotonic pe predicțiile out-of-fold.
- Pragul de decizie e ales pe OOF ca să maximizeze F1 (0,44), nu pe 2025.
- Rezultate 2025 pentru preț ≤ 0: ROC-AUC 0,984, PR-AUC 0,853, Brier 0,022 (față de 0,069 pentru o prognoză constantă), F1 0,80.

**23. De ce calibrare izotonică?**
Probabilitățile din boosting nu sunt bine calibrate. Pentru decizii financiare am nevoie ca „30%” să însemne chiar 30%. Izotonica e neparametrică și păstrează ordinea, deci nu strică ROC-AUC.

## F. Tuning (hiperparametri) și „fine-tuning”

**24. Cum ai făcut fine-tuning-ul?**
Clarifică întâi termenul: **nu există fine-tuning de model pre-antrenat**. Nici LightGBM, nici Gemini nu sunt re-antrenate pe date proprii. Am făcut **optimizare de hiperparametri**:
- **Instrument:** Optuna cu sampler TPE (seed 42), 25 de încercări, doar pentru LightGBM.
- **Date:** ultimele 3 fold-uri walk-forward din 2024. Media MAE pe fold-uri e ponderată liniar, deci fold-urile recente contează mai mult.
- **Spațiul de căutare:**
  - funcția de pierdere: L1 sau Huber;
  - 300–1.200 de arbori;
  - rata de învățare 0,015–0,1;
  - 31–127 de frunze;
  - 30–200 de rânduri minim pe frunză;
  - subsample și colsample;
  - regularizare L2.
- **Rezultat cerere:** L1, 1.100 de arbori, rata 0,053, 32 de frunze.
- **Rezultat preț:** Huber, 300 de arbori, rata 0,025, 87 de frunze. Pragul Huber e 1,35 × MAD al reziduurilor (o estimare robustă a dispersiei).

Parametrii sunt **fixați** în celula 03. Notebook-ul nu reface căutarea, deci nimic nu e reglat pe 2025.

**25. Și celelalte modele?**
- **CatBoost:** parametri standard (MAE, 500 de iterații, adâncime 6).
- **Ridge:** își alege singur regularizarea prin `RidgeCV`, pe 25 de valori între 0,01 și 10.000.
- **Rețeaua neuronală:**
  - AdamW (rată 0,002, weight decay 1e-4), pierdere Huber;
  - cel mult 40 de epoci, cu early stopping după 6 epoci fără îmbunătățire;
  - validarea de oprire: ultimele 60 de zile din setul de antrenare, nu din test.

**26. Și Gemini, l-ai antrenat?**
Nu. Folosesc modelul așa cum e. Controlul vine din:
- prompt (instrucțiunea de sistem);
- schema Pydantic obligatorie;
- poarta de risc deterministă;
- 14 verificări automate;
- feedback: dacă o verificare pică, modelul primește motivul și reîncearcă.

## G. Validare

**27. De ce nu ai folosit k-fold aleator?**
Pe serii de timp, k-fold aleator amestecă viitorul în antrenare și dă erori prea optimiste. Am folosit **walk-forward**: antrenez pe trecut, validez pe perioada următoare. Am 5 fold-uri între iulie 2023 și decembrie 2024, inclusiv vara cu canibalizare solară și episodul Dunkelflaute de €936.

**28. Ce e embargo-ul de 48 h?**
Un gol între sfârșitul antrenării și începutul validării. Lag-urile de 48 h și ferestrele zilnice pot „vedea” peste graniță, iar embargo-ul elimină suprapunerea. Atenție: în aprilie, din cauza schimbării orei, golul real e de 47 h.

**29. Ce sunt ponderile de recență?**
Observațiile mai vechi contează mai puțin: ponderea se înjumătățește la fiecare 2,5 ani. Piața din 2019 e diferită de cea din 2025, dar nu inutilă.

**30. Cum ai testat pe 2025?**
Prin 4 reantrenări trimestriale (ianuarie, aprilie, iulie, octombrie), ca în producție. Fiecare reantrenare folosește toate datele de dinainte, inclusiv trimestrele anterioare din 2025. Hiperparametrii și variabilele au fost fixați înainte de 2025.

**31. Cum știi că diferențele dintre modele sunt reale, nu noroc?**
Folosesc testul **Diebold-Mariano** pe pierderea absolută. Varianța e de tip HAC Newey-West, cu fereastra de 37 h, pentru că erorile orare sunt autocorelate.
- Cerere vs. ENTSO-E: p < 0,0001.
- Preț ansamblu vs. naiv: p < 0,0001.
- Preț ansamblu vs. cel mai bun model individual: p = 0,49, deci nesemnificativ. Spun asta deschis.

## H. Incertitudine și intervale

**32. Cum ai construit intervalele de încredere?**
- LightGBM quantile pentru P10, P25, P50, P75, P80, P90, centrate pe prognoza ansamblului.
- Apoi **CQR** (Conformalized Quantile Regression, Romano 2019) pe o fereastră mobilă de 60 de zile, separat pentru orele de vârf și cele din afara vârfului.
- Cuantilele sunt forțate să fie monotone (fără încrucișări).

**33. De ce a fost nevoie de CQR?**
Intervalele brute erau prea înguste: P10–P90 acoperea doar 56,7% din orele de cerere, în loc de 80%. După CQR, acoperirea e 80,2% la cerere și 81,4% la preț. Fereastra mobilă se adaptează la schimbările de regim și folosește doar zile încheiate până la cutoff.

## I. Econometrie

**34. Ce ți-au spus testele ADF și KPSS?**
- **ADF** (ipoteza nulă: rădăcină unitară) respinge, deci seria pare staționară.
- **KPSS** (ipoteza nulă: staționaritate) respinge, deci pare nestaționară.

Când testele se contrazic, de obicei nivelul seriei sare între regimuri. După scăderea ancorei pe 7 zile, ambele teste indică staționaritate. Asta justifică ținta ancorată.

**35. La ce folosesc STL și ACF?**
- STL separă trendul, sezonalitatea și restul pe prețul zilnic.
- ACF-ul prețului brut scade foarte lent (0,86 la 12 h, 0,89 la 24 h, 0,81 la 168 h): seria e persistentă, cu ciclu zilnic și săptămânal. După scăderea ancorei, autocorelația coboară la 0,63 (24 h) și 0,29 (168 h). De aceea există lag-urile de 48–336 h și termenii Fourier.

## J. Optimizare și bani

**36. Cum funcționează optimizarea bateriei?**
Un MILP zilnic (rezolvat cu HiGHS prin `scipy.optimize.milp`):
- **Variabile pe oră:** încărcare, descărcare, starea de încărcare (SoC) și o variabilă binară.
- **Obiectiv:** maximizez (prețul × energia vândută − prețul × energia cumpărată − uzura).
- **Constrângeri:**
  - puterea ≤ 100 MW;
  - SoC între 0 și 400 MWh;
  - randament √0,92 pe fiecare sens;
  - SoC la final = SoC la start (200 MWh).
- **Variabila binară** interzice încărcarea și descărcarea în aceeași oră. Fără ea, cu prețuri negative, optimizatorul ar „arde” energie încărcând și descărcând simultan.

Bateria e planificată pe **prognoză** și decontată pe **prețul real**.

**37. Cum ai ales semnalul de preț pentru baterie?**
Am testat trei semnale pe septembrie–decembrie 2024, nu pe 2025: P50, mixul 0,2·P10 + 0,6·P50 + 0,2·P90 și media grilei de cuantile. A câștigat P50.

**38. Cum măsori valoarea adăugată de prognoză (alpha)?**
Prin comparații cu același optimizator:
- **Baterie:** pe prognoza mea câștigă €13,81m, iar pe prețurile de acum o săptămână (D-7) €12,49m. Alpha = €1,33m.
- **Oracol:** cu cunoaștere perfectă a prețurilor, prognoza mea capturează 97,1% din oracol, iar D-7 doar 87,7%.

Mesajul cinstit: **majoritatea banilor vine din optimizator**, iar prognoza adaugă €1,33m.

**39. Ce e hedge-ul pe cuantile (newsvendor)?**
Problema clasică a vânzătorului de ziare: dacă lipsa costă mai mult decât surplusul, cumperi peste mediană. Cuantila optimă e τ = c_u / (c_u + c_o).
- c_u = costul unui MWh lipsă; c_o = costul unui MWh în plus.
- Le estimez din prognoza de preț și din probabilitățile de vârf/preț negativ.
- τ e limitat la [0,15; 0,85].

Rezultat: €1,48m economisiți față de cumpărarea P50. Riscul pe cele mai proaste 5% din zile (CVaR95) scade cu 43,7%.

**40. Cum ai calculat intervalele pentru bani?**
Prin **bootstrap circular pe blocuri de 7 zile** (2.000 de reeșantionări). Blocurile păstrează dependența dintre zile consecutive. „Circular” înseamnă că primele și ultimele zile ale anului sunt alese la fel de des ca restul.
- Baterie: interval 95% [€12,33m; €15,30m].
- Alpha baterie: [€1,10m; €1,58m].
- Hedge: [€1,14m; €1,85m].

**41. Cum influențează uzura rezultatul?**
Am rulat MILP-ul la €0,5, €5 și €10/MWh pe sens. Cu uzură mai mare, optimizatorul face mai puține cicluri. La €10/MWh: €9,77m net și 394 de cicluri, față de 598 la €0,5.

## K. Explicabilitate

**42. Cum explici o prognoză?**
TreeSHAP exact pentru fiecare membru-arbore, înmulțit cu ponderea lui. Ridge și rețeaua intră ca un singur termen. Suma contribuțiilor reconstruiește exact prognoza ansamblului, cu eroare de ~10⁻¹³ €/MWh pe toate cele 8.760 de ore. Arborii reprezintă 72% din ponderea ansamblului la preț.

**43. Dă un exemplu.**
- **11 mai 2025, ora 13:** prețul real a fost −250 €/MWh. Modelul a prezis −42. Contribuțiile cele mai mari: interacțiunea sarcină reziduală × SRMC (−36) și sarcina reziduală (−19), adică soare mult și cerere mică.
- **20 ianuarie 2025, ora 17:** prețul real a fost 583 €/MWh. Modelul a prezis 236. A văzut direcția (vânt slab, cerere mare), dar a subestimat amplitudinea. De aceea există clasificatorul de vârf și benzile CQR.

## L. Gemini și LLM

**44. Ce face Gemini în proiect?**
Scrie memo-ul zilnic pentru trader, în limbaj natural, din cifrele motoarelor. Pașii:
1. `gemini-decision-1` dă poarta de risc: regimul desk-ului și severitatea riscului de coadă (0–3).
2. `gemini-4-hydrogen` scrie memo-ul JSON cu 5 blocuri de ordine. Dacă e ocupat (429/503/timeout după 15 s), preia `gemini-3.5-flash-lite`.
3. Memo-ul trece prin 14 verificări automate.

Gemini **nu calculează** volume sau prețuri. Le preia din pachetul de date.

**45. Ce se întâmplă dacă API-ul pică sau nu ai cheie?**
Notebook-ul nu se oprește. Un memo determinist, bazat pe reguli, trece prin aceleași verificări. Cheia se citește doar din `.env` și nu se afișează nicăieri.

**46. Ce verifică cele 14 reguli?**
- **Structură:** schema Pydantic validă, toate cele 5 blocuri prezente.
- **Limite numerice:**
  - τ în [0,10; 0,90];
  - puterea bateriei ≤ limită;
  - SoC în capacitate;
  - bilanțul energetic zilnic;
  - consistența cu planul MILP;
  - prețul limită în [−500; 4.000];
  - volumul în banda conformală ±15%;
  - limita peste P10.
- **Riscul:** „capcana de deficit” (să nu pui plafon P90 la cumpărare în zi de vârf), risc în [0; 3].
- **Calitatea textului:** fără identificatori de cod, fără probabilități brute de tip 0,73.

## M. Inginerie și reproductibilitate

**47. Cum asiguri reproductibilitatea?**
- Seed 42 pentru `random`, numpy, torch, LightGBM, CatBoost, Optuna și bootstrap.
- Versiunile sunt documentate.
- Datele vin dintr-o sursă publică fixă.
- Testul anti-leakage și verificările de reconstrucție SHAP sunt `assert`-uri care opresc rularea dacă pică.

**48. Cum ai pune asta în producție?**
- Un job zilnic la 10:00: preia datele, construiește variabilele și prezice.
- Optimizează bateria și volumul, generează memo-ul și îl trimite desk-ului înainte de 12:00.
- Reantrenare trimestrială.
- Monitorizare: acoperirea benzilor (alertă în afara 75–85%), MAE pe fereastră mobilă, drift pe variabilele principale.

Recomandarea din deck e un **pilot în paralel cu desk-ul (shadow) de 90 de zile**, fără ordine reale.

---

# Partea 3 · Întrebări incomode și răspunsuri oneste

Auditul extern a ridicat aceste puncte. E mai bine să le recunoști tu decât să le descopere evaluatorul.

**49. „Este 2025 cu adevărat nevăzut?”**
Nu complet. Hiperparametrii și variabilele sunt fixate pe 2023–2024. Reantrenările trimestriale folosesc însă și lunile anterioare din 2025, așa cum ar face un desk real. Câteva setări globale (de exemplu media de scalare a portofoliului) folosesc tot anul 2024, inclusiv 31 decembrie după 10:00. Pentru o reluare strictă, ar trebui înghețate la 31 decembrie, ora 10:00.

**50. „τ-ul static din hedge e calculat pe 2025?”**
**În această versiune (GPT), da.** Comparația „τ fix vs. τ dinamic” folosește media τ din 2025 (`np.mean(tau)` în `run_pillar2`). E un reper calculat pe aceleași date pe care îl evaluez (in-sample). Economia totală de €1,48m nu depinde de el; doar împărțirea €0,63m + €0,86m depinde.
Versiunea mea corectată fixează τ din 2024 (0,704): economia rămâne €1,48m, iar împărțirea devine €627.935 + €856.712.

**51. „Cifra de €2,81m e reală?”**
E suma a două comparații cu repere diferite: bateria vs. un plan D-7 (€1,33m) și volumul vs. o ofertă P50 (€1,48m). Nu e „un desk naiv” unic. Trebuie spusă așa, cu ambele repere.

**52. „Costul de dezechilibru e real?”**
Nu, e un model parametric (€10/MWh de bază + componente dependente de preț și regim). Nu am prețuri reale de dezechilibru reBAP în dataset. Economia de €1,48m depinde de această ipoteză. Matricea de sensibilitate arată cum se schimbă la alte niveluri.

**53. „Verificările Gemini garantează că memo-ul e corect?”**
Nu complet. Cele 14 reguli verifică câmpurile structurate (volume, prețuri, τ, putere) și permit toleranțe pe energia pe blocuri. Nu verifică fiecare cifră din textul liber. Notebook-ul spune explicit că cifrele din narațiune trebuie verificate cu datele.
Versiunea mea corectată adaugă o a 15-a regulă care urmărește fiecare cifră din text până la date și verifică bateria oră cu oră.

**54. „Ansamblul de preț e mai bun decât cel mai bun model individual?”**
Pe MAE 2025, diferența (12,07 vs. 12,13) nu e semnificativă statistic (DM p = 0,49). Ansamblul e însă mai bun pe toate metricile (MAE și RMSE) și în ambele perioade (CV și 2025). În plus, aduce intervale și explicații.

**55. „De ce CatBoost are pondere 0 la cerere?”**
Ponderile se optimizează pe date out-of-fold. CatBoost nu aducea informație nouă față de LightGBM, iar LP-ul i-a dat 0. E un rezultat, nu o eroare. Îl păstrez în tabel ca model de comparație.

**56. „Nu ai doar o singură perioadă de validare?”**
Da. Hiperparametrii au fost aleși pe un singur set de fold-uri (2023–2024), fără validare imbricată (nested CV). E o limită pe care o recunosc.

**57. „Prognozele TSO și meteo erau chiar disponibile la 10:00?”**
Datasetul nu are momentul publicării (vintage). Prognoza TSO day-ahead e publicată de obicei dimineața, iar testul de stres meteo arată că rezultatele nu depind de vremea perfectă. Dar nu pot dovedi momentul exact.

---

## Trei fraze de reținut

1. „Am tratat datele cauzal: doar forward-fill și valori din trecut. Testul de corupere dovedește că viitorul nu intră în variabile.”
2. „Am ales modele diferite ca natură și le-am combinat cu ponderi optime out-of-fold. Am demonstrat câștigul cu teste statistice, nu doar cu un MAE mai mic.”
3. „Valoarea se măsoară în bani, cu același optimizator și repere clare. Spun deschis că majoritatea banilor vine din optimizare, iar prognoza adaugă €1,33m plus €1,48m.”
