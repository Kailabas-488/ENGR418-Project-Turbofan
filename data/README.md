# Data: NASA C-MAPSS, FD001

| File | Rows | Content |
|---|---|---|
| `raw/train_FD001.txt` | 20,631 | 100 engines run to failure (128 to 362 cycles each) |
| `raw/test_FD001.txt` | 13,096 | 100 engines truncated before failure (31 to 303 cycles seen) |
| `raw/RUL_FD001.txt` | 100 | true RUL at each test engine's last cycle (7 to 145) |

Source: [NASA PCoE Data Set Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), item 6.
Download: <https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip>
(12,429,152 bytes, retrieved 2026-11-30; the FD001 files are inside the nested `CMAPSSData.zip`).
Checksums: `raw/SHA256SUMS`. Verify with `python scripts/check_setup.py`.

NASA asks that publications acknowledge the repository and the data donors. Cite:
A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data
Repository, NASA Ames Research Center, Moffett Field, CA.

## Columns (26, whitespace-separated, no header)

`unit, cycle, op1, op2, op3, s1 ... s21`. Sensor names from Saxena et al. (2008), Table 2.
"Constant" was checked on the training file.

| # | Symbol | Meaning | FD001 |
|---|---|---|---|
| s1 | T2 | Total temperature at fan inlet | constant |
| s2 | T24 | Total temperature at LPC outlet | |
| s3 | T30 | Total temperature at HPC outlet | |
| s4 | T50 | Total temperature at LPT outlet | |
| s5 | P2 | Pressure at fan inlet | constant |
| s6 | P15 | Total pressure in bypass duct | near-constant (2 values) |
| s7 | P30 | Total pressure at HPC outlet | |
| s8 | Nf | Physical fan speed | |
| s9 | Nc | Physical core speed | |
| s10 | epr | Engine pressure ratio (P50/P2) | constant |
| s11 | Ps30 | Static pressure at HPC outlet | |
| s12 | phi | Ratio of fuel flow to Ps30 | |
| s13 | NRf | Corrected fan speed | |
| s14 | NRc | Corrected core speed | |
| s15 | BPR | Bypass ratio | |
| s16 | farB | Burner fuel-air ratio | constant |
| s17 | htBleed | Bleed enthalpy | |
| s18 | Nf_dmd | Demanded fan speed | constant |
| s19 | PCNfR_dmd | Demanded corrected fan speed | constant |
| s20 | W31 | HPT coolant bleed | |
| s21 | W32 | LPT coolant bleed | |

`op3` is also constant.
