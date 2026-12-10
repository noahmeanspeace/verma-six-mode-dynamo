# Exact Global Optimization of the Verma Six-Mode Magnetohydrodynamic Model

Companion code and verification artifacts for the manuscript:

> **Exact Global Optimization of the Verma Six-Mode Magnetohydrodynamic Model**

- **Author:** Xuhao Yang (ORCID: `0009-0004-8783-9788`)
- **Affiliation:** College of Physics, Sichuan University, Chengdu, China
- **Target Journal:** Physica D: Nonlinear Phenomena
- **License:** MIT

## Quick Start

```bash
pip install -r requirements.txt
pytest
python verify.py
```

Note: `certificates/sharp_polynomials.json.gz` is omitted from this repository to keep the archive lightweight; the other certificate files (`sos_upo_cert.json`, `upper.json`, `lower.json`, `sharp.json`) and their `SHA256SUMS` are included.
