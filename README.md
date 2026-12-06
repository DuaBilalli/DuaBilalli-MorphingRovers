# Morphing Rovers

Zgjidhje për problemin **Morphing Rovers** nga [SpOC 2023](https://www.esa.int/gsp/ACT/projects/spoc-2023) (ESA Advanced Concepts Team, GECCO 2023).

Një rover me 4 forma (maska 11×11) duhet të arrijë mostrat në 30 skenarë (6 harta × 5 skenarë) sa më shpejt. Vektori i vendimit ka 19 133 elemente: 484 parametra të maskave, 18 642 parametra të rrjetit neural dhe 7 hiperparametra. Përshkrimi i plotë i problemit është te [docs/morphing_description.md](docs/morphing_description.md).

Rezultati final: **1.777** fitness mesatar, kundrejt 7.932 të shembullit zyrtar të ESA-s.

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

### Algoritme të përgjithshme mbi të gjithë vektorin

Pesë algoritme standarde u ekzekutuan mbi problemin e plotë prej 19 133 parametrash, të gjitha nga e njëjta pikë nisjeje (shembulli i ESA-s), me të njëjtin buxhet prej 150 vlerësimesh dhe të njëjtin hap fillestar. Kodi: [benchmark.py](benchmark.py); të dhënat e plota: `results/benchmark.csv`.

| Algoritmi | Fitness | Koha |
|---|---|---|
| Random search | 9.268 | 4082 s |
| Hill climbing | 3.607 | 4075 s |
| (1+1)-ES | 3.416 | 3260 s |
| Differential evolution | 4.078 | 3226 s |
| sep-CMA-ES | 4.530 | 2578 s |
| **Ndarja në nënprobleme (kjo zgjidhje)** | **1.777** | – |

Dy vëzhgime:

- Algoritmet me popullatë (DE, sep-CMA-ES) dalin **më keq** se ato me një pikë. Popullata e tyre ka dhjetëra individë, kështu që 150 vlerësime mjaftojnë vetëm për pak gjenerata — shumë pak për të mësuar formën e problemit. Hill climbing dhe (1+1)-ES, përkundrazi, bëjnë 150 hapa të vërtetë përmirësimi.
- Hill climbing dhe (1+1)-ES arrijnë të dy 3.607 te vlerësimi i dhjetë, nga i njëjti hap fillestar. Prej aty hill climbing nuk lëviz më asnjëherë, sepse hapi i tij mbetet i fiksuar, kurse (1+1)-ES e zvogëlon hapin dhe zbret deri në 3.416. Adaptimi i hapit është i vetmi ndryshim mes tyre.

Kurba e plotë e konvergjencës është te `figures/fig6_krahasimi.png`.

### Algoritme brenda nënproblemeve

Çdo rresht është i njëjti nënproblem, me të njëjtën pikë nisjeje; ndryshon vetëm metoda.

| Nënproblemi | Algoritmi më i dobët | Algoritmi më i mirë | Diferenca |
|---|---|---|---|
| Qasja ndaj problemit | sep-CMA-ES i verbër mbi 19 133 parametra — 4.530 | ndarje në nënprobleme — 1.777 | **2.75** |
| Optimizimi i orarit | kërkim lokal — 1.808 | CMA-ES për çdo skenar — 1.777 | 0.031 |
| Planifikimi i rrugës\* | vijë e drejtë — 1.452 | Dijkstra — 1.256 | 0.196 |

\* Rreshti i fundit mat kohën e planifikuar në herësa të Tmin, jo fitness.

Rreshti i parë mban përfundimin kryesor: i njëjti algoritëm, CMA-ES, jep 4.530 kur kërkon verbërisht mbi të gjithë vektorin dhe 1.777 kur kërkon brenda nënproblemeve me nga 8 parametra. Mënyra si formulohet problemi peshon më shumë se zgjedhja e algoritmit.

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
results/          rezultatet e ruajtura (.npy, .pkl, benchmark.csv)
docs/             përshkrimi i problemit
benchmark.py      krahasimi me 5 algoritme të përgjithshme
figures.py        gjeneron figurat
figures/          figurat e gjeneruara (.png)
```

## Instalimi

```
pip install -r requirements.txt
```

## Riprodhimi i rezultatit final

Të gjitha rezultatet e ndërmjetme janë në repo, kështu që çdo hap mund të niset vetëm për vete. Për ta rindërtuar zinxhirin nga zeroja, hapat ekzekutohen në këtë radhë:

```
python -m experiments.step4_masks       # ~10 min
python -m experiments.step6_memory      # ~20 min
python -m experiments.step7_local_optimum
python -m experiments.step8_schedule    # ~15 orë
python -m experiments.step9_segments    # ~15 min
python -m experiments.step10_cma        # ~3 orë
python -m validation.validate results/best_seg8.npy
```

Kohët janë matur në një laptop me 4 bërthama logjike. Hapi 8 është me i gjati; nëse interesi është vetëm verifikimi i numrit final, mjafton komanda e fundit mbi `best_seg8.npy` të ruajtur.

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

### Krahasimi me algoritme të përgjithshme

```
python benchmark.py        # të 5 algoritmet, 150 vlerësime secili
```

Zgjat rreth 4.8 orë në total dhe ruan te `results/benchmark.csv` fitness-in më të mirë pas çdo vlerësimi, për secilin algoritëm. Skedari ekziston tashmë në repo, kështu që figura 6 gjenerohet pa e rinisur krahasimin.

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
python figures.py         # të 6 figurat
python figures.py 1 3     # vetëm figurat 1 dhe 3
```

| Figura | Përmbajtja |
|---|---|
| 1 | trajektoret në 30 skenarët, shembulli i ESA-s kundrejt zgjidhjes finale |
| 2 | harta e shpejtësisë me rrugën e Dijkstra-s kundrejt vijës së drejtë |
| 3 | fitness-i pas çdo hapi të zgjidhjes |
| 4 | fitness-i për skenar, para dhe pas |
| 5 | orari i drejtimit: devijimi për çdo skenar dhe segment |
| 6 | konvergjenca e 5 algoritmeve të përgjithshme kundrejt zgjidhjes finale |

Figurat ruhen te `figures/`. Ato përdorin `best_seg8.npy`, `D_seg8.npy`, `routes_step5.pkl` dhe `benchmark.csv`.