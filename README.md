# Morphing Rovers

Zgjidhje për problemin **Morphing Rovers** nga [SpOC 2023](https://www.esa.int/gsp/ACT/projects/spoc-2023) (ESA Advanced Concepts Team, GECCO 2023).

Një rover me 4 forma (maska 11×11) duhet të arrijë mostrat në 30 skenarë (6 harta × 5 skenarë) sa më shpejt. Vektori i vendimit ka 19 133 elemente: 484 parametra të maskave, 18 642 parametra të rrjetit neural dhe 7 hiperparametra. Përshkrimi i plotë i problemit është te [docs/morphing_description.md](docs/morphing_description.md).

Rezultati final: **1.768**, kundrejt 7.932 të shembullit zyrtar të ESA-s.

## Qasja

Rrjeti neural nuk trajnohet. Peshat e tij vendosen me dorë, kështu që rrjeti sillet si një kontrollues i njohur, dhe pastaj optimizohen vetëm disa parametra:

1. **Maskat**: 4 format nisen me k-means++ mbi copat e terrenit përgjatë rrugëve, pastaj optimizohen me gradient descent (Adam) direkt mbi funksionin e shpejtësisë së ESA-s ([core/masks.py](core/masks.py)).
2. **Planifikimi** (matje, jo pjesë e zgjidhjes): një hartë shpejtësie për 8 drejtime dhe Dijkstra mbi të japin rrugën më të shpejtë për çdo skenar ([core/planner.py](core/planner.py)). Kjo provoi se vija e drejtë nuk është optimale (1.452 kundrejt 1.256 herësa të Tmin) dhe dha kufirin me të cilin krahasohen hapat e mëposhtëm. Harta e shpejtësisë është e llogaritshme falë [core/fastview.py](core/fastview.py), që e nxjerr terrenin rreth 100 herë më shpejt se kodi zyrtar.
3. **Kontrolluesi**: rrjeti shkruhet si *pure pursuit*: kthehet drejt mostrës dhe ndërron formën sa herë lejohet ([core/controller.py](core/controller.py)).
4. **Kujtesa e skenarit**: rrjeti njeh skenarin nga këndi fillestar drejt mostrës dhe shton një kënd devijimi të veçantë për secilin. Lidhja ndërtohet te [core/controller.py](core/controller.py) (`scenario_memory`), këndet kërkohen te [core/offsets.py](core/offsets.py).
5. **Orari i drejtimit**: këndi i devijimit ndryshon në 4 segmente të rrugës, sipas progresit drejt mostrës. Lidhja te `controller.py` (`progress_offsets`), kërkimi te [core/multiphase.py](core/multiphase.py).
6. **8 segmente**: orari ndahet në 8 segmente dhe rafinohet me kërkim lokal. Lidhja te `controller.py` (`progress_schedule`), kërkimi te `multiphase.py` (`search_schedule`). Porta që mbyll kujtesën pas hapit të parë përdor faktorin `Ka`, i cili siguron që ajo të mos rihapet kur këndi i rover-it kalon në zona ku funksioni i ndërtuar nga sistemi linear tejkalon 1.
7. **Optimizim i veçuar për çdo skenar**: fitness-i i një skenari varet vetëm nga rreshti i tij në orar, kështu që problemi ndahet në 30 optimizime të pavarura me nga 8 parametra. Algoritmi u zgjodh me matje, jo me supozim — shih [krahasimin brenda nënproblemit](#brenda-nënproblemit).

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
| Hapi 9: orari me 8 segmente | `D_seg8.npy` | 1.808 |
| Hapi 10: (1+1)-ES për çdo skenar | `best_final.npy` | **1.768** |

Zgjidhja finale verifikohet me `python -m validation.validate results/best_final.npy`.

## Krahasimi i algoritmeve

Dy krahasime, në dy nivele të ndryshme të problemit.

### Mbi të gjithë vektorin

Pesë algoritme standarde mbi problemin e plotë prej 19 133 parametrash, të gjitha nga e njëjta pikë nisjeje (shembulli i ESA-s), me të njëjtin buxhet prej 150 vlerësimesh dhe të njëjtin hap fillestar. Kodi: [benchmark.py](benchmark.py), të dhënat: `results/benchmark.csv`.

| Algoritmi | Fitness |
|---|---|
| Random search | 9.268 |
| Hill climbing | 3.607 |
| (1+1)-ES | 3.416 |
| Differential evolution | 4.078 |
| sep-CMA-ES | 4.530 |
| **Ndarja në nënprobleme (kjo zgjidhje)** | **1.768** |

Dy vëzhgime:

- Algoritmet me popullatë (DE, sep-CMA-ES) dalin **më keq** se ato me një pikë. Popullata e tyre ka dhjetëra individë, kështu që 150 vlerësime mjaftojnë vetëm për pak gjenerata — shumë pak për të mësuar formën e peizazhit. Hill climbing dhe (1+1)-ES bëjnë 150 hapa të vërtetë përmirësimi.
- Hill climbing dhe (1+1)-ES arrijnë të dy 3.607 te vlerësimi i dhjetë, nga e njëjta pikënisje. Prej aty hill climbing nuk lëviz më, sepse hapi i tij mbetet i fiksuar. (1+1)-ES e zvogëlon hapin dhe zbret deri në 3.416.

Kurba e konvergjencës: `figures/fig6_krahasimi.png`.

### Brenda nënproblemit

Tre algoritme mbi nënproblemin e hapit 10: 8 dimensione për skenar, 6 skenarë (një nga çdo hartë), 200 vlerësime secili, të gjitha nga orari i hapit 9. Kodi: [benchmark_sched.py](benchmark_sched.py), të dhënat: `results/benchmark_sched.csv`.

Të tre formojnë një shkallë ku secili shton një aftësi mbi të parin: hill climbing nuk adapton asgjë, (1+1)-ES adapton madhësinë e hapit, CMA-ES adapton madhësinë dhe formën.

Pikënisja (hapi 9), mesatarja e 6 skenarëve: **1.8916**

| Algoritmi | Fitness | Fitimi |
|---|---|---|
| (1+1)-ES | 1.8328 | 0.0588 |
| CMA-ES | 1.8645 | 0.0271 |
| Hill climbing | 1.8854 | 0.0062 |

(1+1)-ES fiton me më shumë se dyfishin e CMA-ES, prandaj hapi 10 e përdor atë. Shpjegimi është i njëjti parim si më lart, një nivel më poshtë: CMA-ES i shpenzon 25 gjenerata duke mësuar një matricë kovariance 8×8, kurse (1+1)-ES bën 200 hapa përmirësimi me të njëjtin buxhet.

Mbi të 30 skenarët fitimi doli 0.0426, më i vogël se 0.0588 i matur mbi 6 skenarë. Kampioni i vogël e mbivlerësoi — kufizim që duhet mbajtur parasysh kur lexohet tabela.

### Përmbledhje

| Nënproblemi | Metoda më e dobët | Metoda më e mirë | Diferenca |
|---|---|---|---|
| Qasja ndaj problemit | sep-CMA-ES mbi 19 133 parametra — 4.530 | ndarje në nënprobleme — 1.768 | **2.76** |
| Planifikimi i rrugës\* | vijë e drejtë — 1.452 | Dijkstra — 1.256 | 0.196 |

\* Mat kohën e planifikuar në herësa të Tmin, jo fitness.

Rreshti i parë mban përfundimin kryesor: i njëjti algoritëm jep 4.530 kur kërkon verbërisht mbi të gjithë vektorin dhe nënproblemet e tij zgjidhen deri në 1.768. Mënyra si formulohet problemi peshon më shumë se zgjedhja e algoritmit.

## Kompleksiteti

Shënimet: S = 30 skenarë, T = hapat maksimalë të simulimit, W ≈ 18 642 peshat e rrjetit, k = 4 maska, P = 121 piksele, V = nyjet e hartës së shpejtësisë, n = copat e terrenit.

Një vlerësim i plotë i fitness-it simulon 30 skenarë, me një kalim përpara të rrjetit për çdo hap kohor: **O(S · T · W)**. Gjithçka tjetër matet në shumëfisha të tij.

| Pjesa | Koha | Hapësira |
|---|---|---|
| Vlerësimi i plotë | O(S·T·W), me p procese pjesëtohet me p | O(N + V) |
| Maskat: k-means++ | O(k·n·P) | O(n·P) |
| Maskat: Adam, I iterime | O(I·n·k·P) | O(n·P) |
| Harta e shpejtësisë | O(V·k·P) | O(V) |
| Dijkstra, rrjet me 8 fqinjë (E = 8V) | O(V log V) | O(V) |
| Kujtesa e skenarit, sistem linear | O(S³) | O(S²) |
| Kërkim koordinatë-për-koordinatë, g segmente, c kandidatë | O(S·g·c·T·W) | O(S·g) |
| (1+1)-ES për skenar, B vlerësime | O(S·B·T·W), me p procese pjesëtohet me p | O(S·g) |

Dy pika:

- **Dekompozimi e ul koston e një vlerësimi me faktorin S.** Te hapi 10, fitness-i i skenarit k varet vetëm nga rreshti k, prandaj një vlerësim simulon një skenar të vetëm: O(T·W) në vend të O(S·T·W). Njëkohësisht dimensioni bie nga 19 126 në 8.
- **`fastview` nuk ndryshon kompleksitetin, ndryshon konstanten.** Nxjerrja e terrenit mbetet O(k·P) për hap, thjesht e vektorizuar. Rreth 100 herë më shpejt, i njëjti rend.

Pjesa optimizuese nuk ka kompleksitet të dobishëm në kuptimin klasik, sepse nuk ka garanci se sa vlerësime duhen për një cilësi të dhënë. Prandaj matet me buxhet vlerësimesh, siç bëjnë të dy benchmark-et.

## Ide të provuara dhe të refuzuara

| Ideja | Rezultati |
|---|---|
| Maskat e ripërshtatura mbi trajektoret reale (Lloyd me kërkim vije) | hapi refuzohet në të tre raundet |
| Këndet e rikërkuara pas maskave | 2.117, më keq se 1.983 |
| Ndërrimi i formës me prag shpejtësie | më i miri 1.974, pra ndërrimi nuk është problemi |
| Pa ndërrim fare të formës | 3.665 |

Dy të parat vijnë nga `experiments/step7_local_optimum.py`, dy të fundit nga `experiments/step7b_switching.py`. Rreshti i tretë i drejtoi përpjekjet nga orari i drejtimit, ku edhe u gjet përmirësimi i vërtetë.

## Struktura

```
morphing_udp.py      kodi zyrtar i problemit (ESA)
core/                modulet kryesore (chromosome, controller, evaluator, masks, planner, ...)
data/                hartat (Maps/), koordinatat e skenarëve, shembulli i roverit
experiments/         skriptet e hapave (step1 ... step10)
validation/          kontrollet finale (validate, verify_clean, test_fastview)
results/             rezultatet e ruajtura (.npy, .pkl, .csv)
docs/                përshkrimi i problemit
benchmark.py         krahasimi mbi të gjithë vektorin
benchmark_sched.py   krahasimi brenda nënproblemit të hapit 10
figures.py           gjeneron figurat
figures/             figurat e gjeneruara (.png)
```

## Instalimi

```
pip install -r requirements.txt
```

## Riprodhimi i rezultatit final

Rezultatet e ndërmjetme janë në repo, prandaj çdo hap mund të niset vetëm për vete. Për ta rindërtuar zinxhirin nga zeroja:

```
python -m experiments.step4_masks
python -m experiments.step6_memory
python -m experiments.step7_local_optimum
python -m experiments.step8_schedule
python -m experiments.step9_segments
python -m experiments.step10_es
python -m validation.validate results/best_final.npy
```

Hapi 8 është dukshëm më i gjati. Nëse interesi është vetëm verifikimi i numrit final, mjafton komanda e fundit mbi `best_final.npy` të ruajtur.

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
| 10 | `experiments.step10_es` | (1+1)-ES i veçantë për çdo skenar (zgjidhja finale) | `best_step7.npy`, `D_seg8.npy` | `D_final.npy`, `best_final.npy` |

Hapi 10 nuk e mbishkruan daljen e hapit 9, kështu që të dy krahasimet mbeten të riprodhueshme. Ai pranon dy argumente opsionale: skenarët (indekse 0–29, të ndara me presje) dhe buxhetin e vlerësimeve për skenar (parazgjedhje 200).

```
python -m experiments.step10_es               # të 30 skenarët
python -m experiments.step10_es 0,4,17 400    # vetëm tre skenarë, me buxhet 400
```

### Krahasimet

```
python benchmark.py          # 5 algoritme mbi 19 133 parametra, 150 vlerësime secili
python benchmark_sched.py    # 3 algoritme mbi nënproblemin e hapit 10, 200 vlerësime secili
```

Të dy ruajnë fitness-in më të mirë pas çdo vlerësimi, te `results/benchmark.csv` dhe `results/benchmark_sched.csv`. Skedarët ekzistojnë në repo, kështu që figurat gjenerohen pa i rinisur krahasimet.

`benchmark_sched.py` pranon skenarët dhe buxhetin si argumente:

```
python benchmark_sched.py 0,5,10,15,20,25 200
```

### Validimi

```
python -m validation.validate results/best_final.npy    # zgjidhja finale
python -m validation.validate results/best_step8.npy    # ose një skedar tjetër
python -m validation.verify_clean                       # rindërton zgjidhjen e hapit 8 dhe e krahason me të ruajturën
python -m validation.test_fastview                      # krahason core/fastview me kodin zyrtar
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

Figurat ruhen te `figures/` dhe përdorin `best_final.npy`, `D_final.npy`, `routes_step5.pkl` dhe `benchmark.csv`.
