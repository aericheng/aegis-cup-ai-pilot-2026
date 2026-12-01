# Notices and attributions

## JSBSim (LGPL 2.1)

The files under `selfplay/gpu/f16/` (`aero.py`, `atmosphere.py`, `engine.py`, `eom.py`, `fcs.py`, `mass.py`, `tables.py` and their helpers) and `selfplay/gpu/f16_batch.py` are a PyTorch port of parts of the [JSBSim](https://github.com/JSBSim-Team/jsbsim) flight dynamics model, version 1.3.1. JSBSim is licensed under the GNU Lesser General Public License, version 2.1, and these files are distributed under the same licence. A copy of the licence text is in `selfplay/gpu/f16/COPYING.LGPL`.

The F-16 aircraft definition (`f16.xml`) and its engine and table data are **not** copied into this repository. They are read at run time from the installed `jsbsim` Python package.

The rest of this repository does not contain JSBSim code. It uses JSBSim as an installed dependency, through the JSBSim wrapper in the organiser's example package (see below).

## Competition materials

The host executable, the example training package (including its JSBSim wrapper, which the arena imports), the baseline SAC weights and the rule documents of the 2026 神盾盃「AI 飛行員擂台賽」 belong to the organiser (NCSIST) and are not redistributed. Protocol constants and scoring behaviour described in this repository were taken from the public announcement, from the organiser's answers to participants' questions, and from matches I recorded against the host.

## Third-party models

- **2026 AI Pilot Challenge (Korea), 1st-place solution**, published at `github.com/idearendil/2026_AI_Pilot_Challenge-1st_Solution` without a licence. Not redistributed: no weights, no converted weights, and no adapter code derived from it. In this project it was used in two ways. As the finals agent, its weights were converted to NumPy and run unmodified behind my own adapter and safety wrapper. For the self-trained models it was a black-box sparring and evaluation opponent: those models never read its weights or code, they only played rounds against it.
- **Other teams' publicly posted models** that I used as local test opponents are not redistributed either.

## Dependencies

Stable-Baselines3, Gymnasium, PyTorch and NumPy are used under their respective licences; see `requirements-lock.txt` for versions.
