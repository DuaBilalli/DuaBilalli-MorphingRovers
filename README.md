# Morphing Rovers

Zgjidhje për problemin **Morphing Rovers** nga [SpOC 2023](https://www.esa.int/gsp/ACT/projects/spoc-2023) (ESA Advanced Concepts Team, GECCO 2023).

Një rover me 4 forma (maska 11×11) duhet të arrijë mostrat në 30 skenarë (6 harta × 5 skenarë) sa më shpejt. Vektori i vendimit ka 19 133 elemente: 484 parametra të maskave, 18 642 parametra të rrjetit neural dhe 7 hiperparametra. Përshkrimi i plotë i problemit është te [docs/morphing_description.md](docs/morphing_description.md).

## Qasja

Rrjeti neural nuk trajnohet. Peshat e tij vendosen me dorë, kështu që rrjeti sillet si një kontrollues i njohur, dhe pastaj optimizohen vetëm disa parametra:

1. **Maskat**: 4 format nisen me k-means++ mbi copat e terrenit përgjatë rrugëve, pastaj optimizohen me gradient descent (Adam) direkt mbi funksionin e shpejtësisë së ESA-s ([core/masks.py](core/masks.py)).
2. **Planifikimi** (matje, jo pjesë e zgjidhjes): një hartë shpejtësie për 8 drejtime dhe Dijkstra mbi të japin rrugën më të shpejtë për çdo skenar ([core/planner.py](core/planner.py)). Kjo provoi se vija e drejtë nuk është optimale (1.45 kundrejt 1.26 herësa të Tmin) dhe dha kufirin me të cilin krahasohen hapat e mëposhtëm. Harta e shpejtësisë është e llogaritshme falë [core/fastview.py](core/fastview.py), që e nxjerr terrenin rreth 100 herë më shpejt se kodi zyrtar.
3. **Kontrolluesi**: rrjeti shkruhet si *pure pursuit*: kthehet drejt mostrës dhe ndërron formën sa herë lejohet ([core/controller.py](core/controller.py)).
4. **Kujtesa e skenarit**: rrjeti njeh skenarin nga këndi fillestar drejt mostrës dhe shton një kënd devijimi të veçantë për secilin. Lidhja ndërtohet te [core/controller.py](core/controller.py) (`scenario_memory`), këndet kërkohen te [core/offsets.py](core/offsets.py).
5. **Orari i drejtimit**: këndi i devijimit ndryshon në 4 segmente të rrugës, sipas progresit drejt mostrës. Lidhja te `controller.py` (`progress_offsets`), kërkimi te [core/multiphase.py](core/multiphase.py).
6. **8 segmente**: orari ndahet në 8 segmente dhe rafinohet me kërkim lokal. Lidhja te `controller.py` (`progress_schedule`), kërkimi te `multiphase.py` (`search_schedule`). Porta që mbyll kujtesën pas hapit të parë përdor faktorin `Ka`, i cili siguron që ajo të mos rihapet kur këndi i rover-it kalon në zona ku funksioni i ndërtuar nga sistemi linear tejkalon 1.
7. **CMA-ES për çdo skenar**: fitness-i i një skenari varet vetëm nga rreshti i tij në orar, kështu që problemi ndahet në 30 optimizime të pavarura me nga 8 parametra ([core/sched_cma.py](core/sched_cma.py)).

## Rezultatet

Fitness-i mesatar në 30 skenarët, sipas kodit zyrtar (më i vogël = më mirë):

| Zgjidhja | Skedari | Fitness |
|---|---|---|
| Shembulli zyrtar i ESA-s | – | 7.932 |
| Hapi 3: kontrolluesi i ndërtuar me dorë | – | 2.361 |
| Hapi 4: maskat e optimizuara | `best_step4.npy` | 2.202 |
| Hapi 6: kujtesa e skenarit | `best_step6.npy` | 1.983 |
| Hapi 7: rafinimi (pa përmirësim, optimum lokal) | `best_step7.npy` | 1.983 |
| Hapi 8: orari me 4 segmente | `best_step8.npy` | 1.856 |
| Hapi 9: orari me 8 segmente | `best_seg8.npy` | 1.808 |
| Hapi 10: CMA-ES për çdo skenar (finale) | `best_seg8.npy` | **1.777** |

Vlerat mund të rimerren me `python -m validation.validate results/<skedari>`.

## Krahasimi i algoritmeve

Çdo rresht është i njëjti nënproblem, me të njëjtën pikë nisjeje; ndryshon vetëm metoda.

| Nënproblemi | Algoritmi më i dobët | Algoritmi më i mirë | Diferenca |
|---|---|---|---|
| Qasja ndaj problemit | sep-CMA-ES i verbër mbi 19 133 parametra — 3.43 | ndarje në nënprobleme — 1.777 | **1.65** |
| Optimizimi i orarit | kërkim lokal — 1.808 | CMA-ES për çdo skenar — 1.777 | 0.031 |
| Planifikimi i rrugës\* | vijë e drejtë — 1.452 | Dijkstra — 1.256 | 0.196 |

\* Rreshti i fundit mat kohën e planifikuar në herësa të Tmin, jo fitness.

Rreshti i parë mban përfundimin kryesor: i njëjti algoritëm, CMA-ES, jep 3.43 kur kërkon verbërisht mbi të gjithë vektorin dhe 1.777 kur kërkon brenda nënproblemeve. Mënyra si formulohet problemi peshon më shumë se zgjedhja e algoritmit.

## Ide të provuara dhe të refuzuara

| Ideja | Rezultati |
|---|---|
| Maskat e ripërshtatura mbi trajektoret reale (Lloyd me kërkim vije) | hapi refuzohet në të tre raundet |
| Këndet e rikërkuara pas maskave | 2.117, më keq se 1.983 |
| Forca e kthesës, provuar nga 1.5 deri 8 | vlera 4 është optimali (2.5 jep 2.045, 6 jep 2.002) |
| Ndërrimi i formës me prag shpejtësie | më i miri 1.974, pra ndërrimi nuk është problemi |
| Pa ndërrim fare të formës | 3.665 |
| 13 segmente me pragje të dendura pranë mostrës | 1.812, më keq se 8 segmente |
| Mos-ndërrimi i formës gjatë kthesës fillestare | 1.866, dukshëm më keq |

## Struktura

```
morphing_udp.py   kodi zyrtar i problemit (ESA)
core/             modulet kryesore (chromosome, controller, evaluator, masks, planner, ...)
data/             hartat (Maps/), koordinatat e skenarëve, shembulli i roverit
experiments/      skriptet e hapave (step1 ... step10)
validation/       kontrollet finale (validate, verify_clean, test_fastview)
results/          rezultatet e ruajtura (.npy, .pkl)
docs/             përshkrimi i problemit
figures.py        gjeneron figurat
figures/          figurat e gjeneruara (.png)
```

## Instalimi

```
pip install -r requirements.txt
```

## Ekzekutimi

Skriptet mund të nisen nga rrënja e projektit si module (`python -m experiments.step8_schedule`) ose direkt si skedarë (`python experiments/step8_schedule.py`, ose me butonin Run në editor). Secili skript e shton vetë rrënjën e projektit te `sys.path`, kështu që importet `core` dhe `morphing_udp` gjenden në të dyja rastet.

### Hapat

| Hapi | Skripti | Çfarë bën | Lexon | Ruan |
|---|---|---|---|---|
| 1 | `experiments.step1_check` | vlerëson shembullin zyrtar | – | – |
| 2 | `experiments.step2_check_par` | vlerësim paralel (4 procese) | – | – |
| 3 | `experiments.step3_controller` | maskat + kontrolluesi pure pursuit | – | – |
| 4 | `experiments.step4_masks` | optimizon 4 maskat | – | `best_step4.npy` |
| 5 | `experiments.step5_dijkstra` | rrugët më të shpejta me Dijkstra (krahasim) | `best_step4.npy` | `routes_step5.pkl` |
| 6 | `experiments.step6_memory` | kënd devijimi për çdo skenar | `best_step4.npy` | `best_step6.npy`, `deltas_step6.npy` |
| 7 | `experiments.step7_local_optimum` | rafinon maskat dhe këndet, kontrollon optimumin lokal | `best_step6.npy`, `deltas_step6.npy` | `best_step7.npy`, `deltas_step7.npy` |
| 7b | `experiments.step7b_switching` | krahason rregulla për ndërrimin e formës | `best_step7.npy` | – |
| 8 | `experiments.step8_schedule` | orari i drejtimit në 4 segmente | `best_step7.npy`, `deltas_step7.npy` | `best_step8.npy`, `mp_D_tuned.npy` |
| 9 | `experiments.step9_segments` | orari në 8 segmente, kërkim lokal (ruan pas çdo segmenti) | `best_step8.npy`, `mp_D_tuned.npy` | `D_seg8.npy`, `best_seg8.npy` |
| 10 | `experiments.step10_cma` | CMA-ES i veçantë për çdo skenar mbi orarin me 8 segmente (zgjidhja finale) | `best_step7.npy`, `D_seg8.npy` | `D_seg8.npy`, `best_seg8.npy` (i mbishkruan) |

Skedarët ruhen te `results/`. Rezultatet e ruajtura janë në repo, kështu që çdo hap mund të niset edhe pa i rinisur hapat e mëparshëm.

```
python -m experiments.step1_check
python -m experiments.step8_schedule
```

Hapi 10 pranon dy argumente opsionale: skenarët (indekse 0–29, të ndara me presje) dhe numrin e gjeneratave (parazgjedhje 25). Rezultatet printohen vetëm kur mbarojnë të gjithë skenarët, dhe me të 30 skenarët kjo zgjat gjatë.

```
python -m experiments.step10_cma               # të 30 skenarët, 25 gjenerata
python -m experiments.step10_cma 0,4,17 40     # vetëm skenarët 0, 4 dhe 17, me 40 gjenerata
```

### Validimi

```
python -m validation.validate results/best_seg8.npy    # zgjidhja finale
python -m validation.validate results/best_step8.npy   # ose një skedar tjetër
python -m validation.verify_clean                      # rindërton zgjidhjen e hapit 8 dhe e krahason me të ruajturën
python -m validation.test_fastview                     # krahason core/fastview me kodin zyrtar
```

`validate` kontrollon gjatësinë e vektorit, kufijtë, hiperparametrat dhe qendrat e maskave, pastaj printon tabelën e fitness-it për çdo skenar.

## Figurat

```
python figures.py         # të 5 figurat
python figures.py 1 3     # vetëm figurat 1 dhe 3
```

Figurat ruhen te `figures/`: trajektoret në 30 skenarët, harta e shpejtësisë me Dijkstra, kurba e progresit, fitness-i për skenar para dhe pas, dhe orari i drejtimit. Ato përdorin `best_seg8.npy`, `D_seg8.npy` dhe `routes_step5.pkl`.
