# ERA reliability codes (Technical University of Munich)

Python codes of subset simulation with adaptive conditional sampling (`SuS.py`, `aCS.py`,
`corr_factor.py`) and of improved cross-entropy importance sampling with Gaussian mixtures
(`iCE_GM.py`, `EMGM.py`) and von Mises-Fisher-Nakagami mixtures (`iCE_vMFNM.py`, `EMvMFNM.py`),
with their utilities (`ERADist.py`, `ERANataf.py`, `Sim_Sobol_indices.py`), from the Engineering Risk
Analysis Group, Technical University of Munich:
<https://www.cee.ed.tum.de/era/software/reliability/> (version 2022, MIT license, see `LICENSE`).

They are used, unchanged except for the two compatibility fixes below, as comparison methods in the
paper. The fixes are needed with numpy >= 2 and do not change any computation:

* `SuS.py`, lines 140 and 143: `np.int(nF[j])` replaced by `int(nF[j])` (`np.int` was removed from numpy);
* `iCE_vMFNM.py`, line 323: `l = kappa` replaced by `l = float(np.asarray(kappa).reshape(-1)[0])`
  (`kappa` may be an array of size 1).
