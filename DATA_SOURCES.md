# Data sources

The external numerical inputs are four CSV exports from the CMS data release for *Observation of an excess at the top quark pair production threshold in the single-lepton channel*, CMS TOP-25-002. The release is HEPData record `ins3193629`, version 1. [CMS paper](https://arxiv.org/abs/2608.19546), [HEPData record](https://doi.org/10.17182/hepdata.169596.v1).

| Local snapshot | CMS entry | Use here | Source |
| --- | --- | --- | --- |
| [`t6.csv`](data/hepdata/t6.csv) | Fig. 8a | Pre-fit reconstructed bins and template normalization for the illustrative response. The observed counts also cross-check the post-fit export. | [Table 6](https://doi.org/10.17182/hepdata.169596.v1/t6) |
| [`t7.csv`](data/hepdata/t7.csv) | Fig. 8b | Published reconstructed post-fit model, marginal uncertainty, and data counts for the descriptive plot in Fig. 10. | [Table 7](https://doi.org/10.17182/hepdata.169596.v1/t7) |
| [`t8.csv`](data/hepdata/t8.csv) | Fig. 10 | Observed and expected likelihood scans for the CMS simplified template cross section. The recorded minimum and nominal crossings in Fig. 9 are derived from this table. | [Table 8](https://doi.org/10.17182/hepdata.169596.v1/t8) |
| [`t9.csv`](data/hepdata/t9.csv) | Additional material Fig. 17 | Parton-level three-dimensional template. The analysis uses the conditional angular probabilities of its `eta_t` component in each relative-velocity bin. | [Table 9](https://doi.org/10.17182/hepdata.169596.v1/t9) |

The four exports are retained byte-for-byte from the supplied data archive. The received checksums are in [`data/hepdata/public_tables_sha256.json`](data/hepdata/public_tables_sha256.json). [`MANIFEST.sha256`](MANIFEST.sha256) checks these inputs and all archived reference files. The full pipeline reads the bundled snapshots and requires no HEPData connection.

## Statistical interpretation

The published CMS likelihood is one-dimensional in the CMS template normalization. Applying it to a mixed signal requires equivalence of the reconstructed category templates and compatible nuisance dependence. The post-fit plot displays published results. The model study uses seven relative-velocity bins with nine conditional angular bins each, as well as the seven-bin sum. Its signed deviations, response and nuisance prescriptions, count-only geometry, and luminosity extrapolations are model calculations. The 63-versus-seven-bin comparison, expected contours, and square roots of Asimov likelihood ratios apply to those benchmark and uncertainty assumptions.
