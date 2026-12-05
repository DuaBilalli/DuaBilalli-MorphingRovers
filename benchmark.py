"""Krahasim algoritmesh optimizimi mbi te njejtin problem me buxhet te barabarte"""

import os, sys, csv, time, pathlib, numpy as np

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in [HERE.parent, *HERE.parents] if (p / "morphing_udp.py").exists())
for sub in ("", "core", "src", "experiments", "validation"):
    p = ROOT / sub
    if p.is_dir() and str(p) not in sys.path: sys.path.insert(0, str(p))
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

import morphing_udp as m
from evaluator import Evaluator

N = 19126 # parametrat e vazhdueshem, 7 hiperparametrat mbeten fiks
LB, UB = -100.0, 100.0