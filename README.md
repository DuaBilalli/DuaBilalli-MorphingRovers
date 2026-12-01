# Morphing Rovers

Zgjidhje për problemin **Morphing Rovers** nga [SpOC 2023](https://www.esa.int/gsp/ACT/projects/spoc-2023) (ESA Advanced Concepts Team, GECCO 2023).

Një rover me 4 forma (maska 11×11) duhet të arrijë mostrat në 30 skenarë (6 harta × 5 skenarë) sa më shpejt. Vektori i vendimit ka 19 133 elemente: 484 parametra të maskave, 18 642 parametra të rrjetit neural dhe 7 hiperparametra. Përshkrimi i plotë i problemit është te [docs/morphing_description.md](docs/morphing_description.md).

## Qasja

Rrjeti neural nuk trajnohet. Peshat e tij vendosen me dorë, kështu që rrjeti sillet si një kontrollues i njohur, dhe pastaj optimizohen vetëm disa parametra:

1. **Maskat**: 4 format gjenden me një grupim të ngjashëm me k-means mbi copat e terrenit përgjatë rrugëve ([core/masks.py](core/masks.py)).
2. **Kontrolluesi**: rrjeti shkruhet si *pure pursuit*: kthehet drejt mostrës dhe ndërron formën sa herë lejohet ([core/controller.py](core/controller.py)).
3. **Kujtesa e skenarit**: rrjeti njeh skenarin nga këndi fillestar drejt mostrës dhe shton një kënd devijimi të veçantë për secilin ([core/offsets.py](core/offsets.py)).
4. **Orari i drejtimit**: këndi i devijimit ndryshon në 4 segmente të rrugës, sipas progresit drejt mostrës ([core/multiphase.py](core/multiphase.py)).

## Struktura

```
morphing_udp.py   kodi zyrtar i problemit (ESA)
core/             modulet kryesore (chromosome, controller, evaluator, masks, planner, ...)
data/             hartat (Maps/), koordinatat e skenarëve, shembulli i roverit
experiments/      skriptet e hapave (step1 ... step8)
validation/       kontrollet finale (validate, verify_clean, test_fastview)
results/          rezultatet e ruajtura (.npy, .pkl)
docs/             përshkrimi i problemit
```

## Instalimi

```
pip install -r requirements.txt
```

## Ekzekutimi

Të gjitha skriptet nisen nga rrënja e projektit si module (`python -m ...`), që importet `core` dhe `morphing_udp` të gjenden.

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
| 8 | `experiments.step8_schedule` | orari i drejtimit në 4 segmente (zgjidhja finale) | `best_step7.npy`, `deltas_step7.npy` | `best_step8.npy`, `mp_D_tuned.npy` |

Skedarët ruhen te `results/`. Rezultatet e ruajtura janë në repo, kështu që çdo hap mund të niset edhe pa i rinisur hapat e mëparshëm.

```
python -m experiments.step1_check
python -m experiments.step8_schedule
```

### Validimi

```
python -m validation.validate                          # kontrollon results/best_step8.npy
python -m validation.validate results/best_step7.npy   # ose një skedar tjetër
python -m validation.verify_clean                      # rindërton zgjidhjen finale dhe e krahason me të ruajturën
python -m validation.test_fastview                     # krahason core/fastview me kodin zyrtar
```

`validate` kontrollon gjatësinë e vektorit, kufijtë, hiperparametrat dhe qendrat e maskave, pastaj printon tabelën e fitness-it për çdo skenar.

## Licenca

[MIT](LICENSE)
