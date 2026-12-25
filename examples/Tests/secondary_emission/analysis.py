# -*- coding: utf-8 -*-

import numpy as np
import json
import h5py
filename = "diags/history.h5"

def lyeDekker(engInc,EMax):
    return 1.379*(1-np.exp(-(1.844*engInc/EMax)**1.35))/(1.844*engInc/EMax)**0.35

def vaughan(engInc,EMax,E0,k1,k2):
    v = np.maximum(0.0,(engInc-E0)/(EMax-E0))
    k = (k1+k2)/2-(k1-k2)/np.pi*np.arctan(np.pi*np.log(v))
    return (v*np.exp(1-v))**k

def vaughanCombined(engInc,EMax,E0,k1,k2):
    delta2 = lyeDekker(engInc,EMax)
    delta1 = vaughan(engInc,EMax,E0,k1,k2)
    v = np.maximum(0.0,(engInc-E0)/(EMax-E0))
    v3 = (1/k2-0.25)
    return (delta1+delta2)/2 - (delta1-delta2)/np.pi*np.arctan(np.pi*np.log(v/v3))
# funcF = if(x<=1.0, (x*exp(1-x))**0.56, if(x<=3.6, (x*exp(1-x))**0.25, 1.125/x**0.35) )

def numericalSEY(x, EMax, Eth):
    '''This is the exact function used to calculate SEY
    '''
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=np.float64))

    out = np.zeros_like(x_arr, dtype=np.float64)
    xs = (x_arr - Eth) / (EMax - Eth)

    m1 = (xs > 0.0) & (xs <= 1.0)
    m2 = (xs > 1.0) & (xs <= 3.6)
    m3 = xs > 3.6

    x1, x2, x3 = xs[m1], xs[m2], xs[m3]

    out[m1] = (x1 * np.exp(1.0 - x1)) ** 0.56
    out[m2] = (x2 * np.exp(1.0 - x2)) ** 0.25
    out[m3] = 1.125 / (x3**0.35)

    return float(out[0]) if is_scalar else out





with open('pywarpx_used_inputs.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
    emit_energy = data["emit_energy"]
    sigmaMax = data["sigmaMax"]
    Emax = data["Emax"]
    Eth = data.pop("Eth", 5.0)
    
with h5py.File(filename, 'r') as f:
    # List all top-level groups/datasets
    #print(list(f.keys()))
    
    # Load a dataset into a NumPy array
    anodeCurrent = f['anodeCurrent'][()]
    cathodeCurrent = f['cathodeCurrent'][()]
    anodeCurrentSS = anodeCurrent[-int(len(anodeCurrent)/2):]        # steady state
    cathodeCurrentSS = cathodeCurrent[-int(len(cathodeCurrent)/2):]  # steady state
    sey = cathodeCurrentSS.mean()/anodeCurrentSS.mean()
    
k1=0.62
k2=0.25
sey_theory = sigmaMax*numericalSEY(emit_energy,Emax,Eth)
error = abs(sey_theory - sey)/sey
print(f"SEY Theory: {sey_theory:0.3f}")
print(f"SEY Sim: {sey:0.3f}")
print(f"SEY Error: {error:0.3f}")
assert error < 0.01