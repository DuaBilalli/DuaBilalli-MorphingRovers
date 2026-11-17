"""Kontrolluesi i ndertuar: roveri kthehet drejt mostres dhe nderron formen sa here lejohet"""
import numpy as np
import chromosome as ch

IDENTITY = 3 # Hardtanh: y = x per x ne [-1, 1] pra nuk e ndryshon sinjalin
def pure_pursuit(x, gain=4.0):
    """shkruan ne x rrjetin: dalja e kthesës = gain * (kendi drejt mostres / pi), dalja e formës = +1
    hyrja s[2] = kend/pi eshte ne [-1,1]
    me gain=4 kthesa behet clamp(kend, -pi/4, pi/4)"""
    ch.set_hyper(x, [0, 0, 0, IDENTITY, 0, IDENTITY, IDENTITY]) # a2,a4,a5 = identitet
    ch.weight(x, 'inp')[0, 2] = 1.0 # s[2] -> neuroni 0 i h1
    ch.weight(x, 'lin3')[0, 0] = 1.0 # h1[0] -> h2[0]
    ch.weight(x, 'lin4')[0, 0] = 1.0 # h2[0] -> h3[0]
    ch.weight(x, 'out')[1, 0] = gain # h3[0] -> dalja e ktheses
    ch.bias(x, 'out')[0] = 1.0 # dalja e formes gjithmone > 0: nderro kur mundesh
    return x