# DuaBilalli-MorphingRovers

## Struktura

```
morphing_udp.py  kodi i gatshëm i problemit (ESA)
core/          modulet kryesore (chromosome, controller, evaluator, ...)
data/          hartat, koordinatat, shembulli i roverit
experiments/   skriptet e hapave (step1 ... step8)
validation/    kontrollet finale (validate, verify_clean, test_fastview)
results/       rezultatet e ruajtura (.npy, .pkl)
docs/          përshkrimi i problemit
```

## Ekzekutimi

Skriptet nisen nga rrënja e projektit si module:

```
python -m experiments.step1_check
python -m experiments.step8_schedule
python -m validation.validate
python -m validation.validate results/best_step7.npy
```
