# Aggregate measurements for abdominal CT segmentation

HAM-DCF U-Net project, version 1.2.0, 14 December 2026. [Versioned software and data](https://github.com/sunjingzheng/HAM-DCF-UNet-CT/releases/tag/v1.2.0).

Run `python verify.py` from the extracted package root. The CSV files use UTF-8, comma delimiters, decimal points and one header row. Study measurements come from archived experiment records. The literature rows retain the values reported in the manuscript. These files contain no patient-level observations.

## Manuscript crosswalk

The [five original tables and notes](../README.md#manuscript-tables) cover 31 rows. Each CSV preserves the precision of the manuscript. In tables 1–3 and 5 the last eight fields give organ Dice percentages in the same order. The CSV column hd95_reported in Table 1 preserves literature values across different protocols. See the [reference map](paper/references.csv) for the citation keys and DOI links.

| Table | Measurement source |
|---|---|
| [1. Synapse comparisons](paper/table_1.csv) | The first 15 rows are literature reports. The final row is pipeline / final. |
| [2. Architecture](paper/table_2.csv) | fusion_ablation / base, ham, dcf, then pipeline / final. |
| [3. Attention](paper/table_3.csv) | fusion_ablation / base, mamba, mamba_dcf. |
| [4. Convergence](paper/table_4.csv) | Seed 1234 in convergence.csv. DTB maps to first_epoch, DTT to peak_epoch and ATPE to mean_seconds. |
| [5. Fusion](paper/table_5.csv) | pipeline / corrected_2d, standalone_3d, gallbladder_liver, final. Rows 1 and 2 are inputs. Row 3 already contains 3D information. Row 4 adds spleen projection. |

Repeated rows refer to the same measurements. The verifier compares the manuscript CSVs to the displayed tables, recalculates study summaries and checks the manuscript values at publication precision. It does not re-evaluate the published methods.

## Cohorts and comparison groups

| Value of experiment | Cases | Reading the arms |
|---|---:|---|
| single_2d | 12 | Single-model Synapse replay. Base, HAM, DCF-Up and their combination. |
| fusion_ablation | 12 | Synapse fusion alternatives with the indicated 2D branch. The full comparison appears once as pipeline / final. |
| pipeline | 12 | The corrected 2D ensemble and standalone 3D predictions are separate inputs. The intermediate and final rows follow the two projections in order. |
| external_primary | 38 | Exploratory TotalSegmentator evaluation of base, archived scalar and dynamic variants. |
| external_narrow_abdominal_stratum | 12 | A nested subset of the 38 external cases. Never add it to the primary count. |

The first three groups share the same Synapse evaluation volumes. The development process used their results. The external arms exclude the full 2D–3D pipeline. Arm names apply within a group. Do not pool rows across groups.

## Spatial measurements

- [summary.csv](summary.csv) has one row per experiment and arm. The field cases counts volumes. The field present_pairs counts organ–volume pairs with a positive reference. The field misses counts empty predictions for such pairs.
- [organs.csv](organs.csv) adds organ to the row key. The fields present and missed give the denominators and missed pairs for each organ.
- dice_pct averages Dice scores over reference-positive cases for each organ. A missed organ contributes zero. The summary gives equal weight to each of the eight organ means.
- strict_hd95_mm gives the mean of per-case 95th-percentile symmetric surface distances in physical millimetres, then the equal-weight organ mean. A miss leaves the affected organ and overall HD95 undefined, represented by an empty field. The archived scalar external arm has three misses. Absent references have no weight in either macro score.

## Internal validation

- [learning_curves.csv](learning_curves.csv) uses seed, arm and one-based epoch as its key. It reports validation_dice_pct and training_seconds for 150 epochs per run on a separate 14/4 Synapse training/validation split.
- [convergence.csv](convergence.csv) reports the fixed threshold target_pct, the first epoch reaching it, the first peak epoch and mean training seconds per epoch. The fixed threshold is the peak validation Dice of the seed 1234 baseline. Time depends on hardware and workload.
- The HAM-containing arms for seed 4321 use a dynamic residual gate. Treat them as a separate experiment. Pooling the two seeds would mix architectures.

## Verification boundary

[replay.json](replay.json) summarizes a CPU rerun of fusion from archived masks. Its digests identify the fusion source, three export manifests, the 3D checkpoint and the bundle of output array digests. SHA256SUMS uses paths relative to the package root. Public checks verify the included bytes and internal arithmetic. Recomputing case metrics or paired intervals requires case-level data and appropriate access.
