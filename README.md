# Brainmaps

Reusable framework for the acquisition, harmonization,
parcellation and spatial statistical analysis of normative
human brain annotations.

## Overview

The framework provides a common biological reference
for regional neuroimaging and connectomic analyses,
independently of disease-specific statistical models.

## Components

- Normative brain annotation acquisition and inventory
- Curated catalogue of 38 biological brain maps
- Surface and volumetric parcellation
- Canonical atlas and regional label validation
- Hemisphere-specific coverage handling
- Spatial null models using Vasa rotations
- Spatially corrected regional correlations
- Multiple-comparison correction

## Biological domains

The curated catalogue contains 38 annotations across
11 biological domains:

| Domain | Maps |
|---|---:|
| Morphology | 1 |
| Microstructure | 1 |
| Metabolism | 3 |
| Intersubject variability | 1 |
| Functional hierarchy | 4 |
| Genomics | 1 |
| Development | 2 |
| Receptors and transporters | 21 |
| Synaptic density | 1 |
| Neuroimmune organization | 2 |
| Epigenetics | 1 |
| Total | 38 |

The annotation inventory is available in
`catalogue/brainmaps38.tsv`.

## Atlas implementation

The original implementation uses Schaefer-100
(17 networks) and Tian S1 (16 subcortical regions),
with explicit cortical and subcortical coverage tracking.

Cortical-only annotations do not receive imputed
subcortical values.

Spatial inference preserves hemisphere-specific
coverage where applicable.

## Associated projects

- [Multiplex](https://github.com/MultiModal-FTD/multiplex)
- [SC-FC Connectome](https://github.com/MultiModal-FTD/scfc_connectome)

Disease-specific modelling and interpretation remain
within the respective study repositories.

## Development status

Research software extracted from the November 2026
analytical workflows.

The modular implementation requires end-to-end
validation against the original frozen analyses.

No participant-level data are distributed.
