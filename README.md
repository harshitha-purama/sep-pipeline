# SEP pipeline: following a nerve signal from arm to brain

Somatosensory evoked potential (SEP) analysis across nerve, spinal cord and scalp recordings, using public data from OpenNeuro.

When the median nerve is stimulated at the wrist, the signal passes the brachial plexus, reaches the cervical spinal cord and arrives at the somatosensory cortex about 20 ms later. This project measures each stage in the same people and estimates the **central conduction time**, the delay between the spinal cord and cortex.

## Main result

In the first 6 participants of [OpenNeuro ds004388](https://doi.org/10.18112/openneuro.ds004388.v1.0.0) (500 stimuli each):

| Response | Recorded at | Valid in | Latency (mean ± SD) | Amplitude (mean) |
|---|---|---|---|---|
| N9 | Erb's point (peripheral nerve) | 5 of 6 | 10.3 ± 0.7 ms | -2.7 µV |
| N13 | SC6 (cervical spinal cord) | 6 of 6 | 13.5 ± 0.8 ms | -1.4 µV |
| N20 | CP4 (scalp) | 6 of 6 | 19.3 ± 1.0 ms | -3.8 µV |

**Central conduction time (N13 to N20): 5.8 ± 0.3 ms**, range 5.5 to 6.1 ms, n = 6.

Means use valid peaks only.

![Average responses at the nerve, spinal cord and scalp](results/figures/sep_fixed_channels.png)

*Grey: each participant. Black: group average. Blue: the search window for each response.*

<details>
<summary>Results for each participant</summary>

| Participant | N9 (ms) | N13 (ms) | N20 (ms) | N13 to N20 (ms) |
|---|---|---|---|---|
| sub-001 | 10.8 | 13.5 | 19.5 | 6.0 |
| sub-002 | 9.8 | 13.1 | 18.8 | 5.7 |
| sub-003 | 11.0 | 14.8 | 20.9 | 6.1 |
| sub-004 | 10.3 | 13.9 | 19.8 | 5.9 |
| sub-005 | not valid | 12.9 | 18.4 | 5.5 |
| sub-006 | 9.4 | 12.7 | 18.2 | 5.5 |

Amplitudes and z-scores are in [`results/sep_fixed_channels.csv`](results/sep_fixed_channels.csv).

</details>

## Method

Each response is read from one channel, with its polarity and search window fixed in the code:

| Response | Channel | Reference | Expected peak | Window |
|---|---|---|---|---|
| N9 | EP | as recorded | negative | 7 to 13 ms |
| N13 | SC6 | AC | negative | 11 to 16 ms |
| N20 | CP4 | Fz | negative | 17 to 24 ms |

1. Interpolate across the stimulus artefact (-2 to 5 ms), before filtering so that it cannot ring into the response.
2. Band-pass filter, 30 to 400 Hz.
3. Cut epochs from -100 to 80 ms and subtract the -100 to -10 ms baseline.
4. Average all trials and find the most negative point in the window.
5. Accept the peak only if it is negative, a local minimum, at least 3 baseline SDs from zero and not on the edge of its window.

The tests use simulated recordings to check that known latencies are recovered through the artefact, and that wrong-polarity or absent responses are rejected.

### Why the first version was replaced

The first version (`src/real_data_pipeline.py`) took the largest absolute value across all channels, in one participant. That can select the wrong electrode or polarity: its "N20" was a positive peak on a frontal channel, and its "N13" sat at the edge of the search window. The version above fixes the channel, polarity and window, and rejects peaks that fail the checks. The old script and outputs are kept only as a record.

## Limitations

- Six participants, the first six in the dataset. All summary values are descriptive.
- N9 in sub-005 was 2.3 SDs from baseline, below the cutoff of 3, so it is reported as not valid.
- N13 in sub-004 only just passed, at 3.15 SDs.
- Cardiac artefact is not removed. Stimuli are not locked to the heartbeat, so averaging reduces it but may not eliminate it.
- Latencies have not been compared with clinical norms, which depend on the filter and electrode setup. This is not a diagnostic tool.

## Run it

**In the browser:** [open the notebook in Colab](https://colab.research.google.com/github/harshitha-purama/sep-pipeline/blob/main/notebooks/rerun_sep_fixed_channels.ipynb) and choose **Runtime > Run all**. It downloads the recordings and reproduces the results above.

**Locally:**

```bash
git clone https://github.com/harshitha-purama/sep-pipeline.git
cd sep-pipeline
pip install mne numpy scipy pandas matplotlib pytest awscli
python -m pytest tests
```

The recordings are too large for this repository. Download them from OpenNeuro (no account needed). For one participant:

```bash
aws --no-sign-request s3 cp s3://openneuro.org/ds004388/sub-001/eeg/ data/ds004388/sub-001/eeg/ \
  --recursive --exclude "*" --include "*task-median_run-*_eeg.set" --include "*task-median_run-*_eeg.fdt"
```

Repeat for the other participants, then run:

```bash
python src/sep_fixed_channels.py --subjects sub-001 sub-002 sub-003 sub-004 sub-005 sub-006
```

## Repository layout

```
src/sep_fixed_channels.py                     main analysis
notebooks/rerun_sep_fixed_channels.ipynb      reproduces the main result in Colab
tests/                                        tests on simulated recordings
results/sep_fixed_channels.csv                results for each participant
results/sep_fixed_channels_summary.csv        group summary
results/figures/sep_fixed_channels.png        main figure
```

<details>
<summary>Earlier development work</summary>

These scripts came before the main analysis, and none of the results above depend on them. `src/icc_analysis.py` also needs `pingouin`.

- `src/real_data_pipeline.py`: the replaced first version, run on sub-001.
- `src/sep_pipeline.py`, `src/cross_modal_comparison.py`, `src/icc_analysis.py`, `src/generate_report.py`: built on the MNE somatosensory **MEG** sample, which is one person. Gradiometers and magnetometers stood in for two recording types; they are not spinal or scalp recordings.
- The intraclass correlations in `results/icc_table.csv` come from random splits of that one person's trials ("pseudo-subjects"). They do not measure reliability between people. The P25 and N35 windows also overlap, and in `results/report.txt` both picked the same 40 ms peak.

</details>

## Next steps

- Run all participants in the dataset.
- Remove cardiac artefact and check whether N13 becomes clearer.
- Measure split-half reliability within each participant.

## References

- Nierula B, Stephani T, Kaptan M, et al. *Somatosensory evoked potentials in the human spinal cord to mixed nerve stimulation.* OpenNeuro ds004388. [doi:10.18112/openneuro.ds004388.v1.0.0](https://doi.org/10.18112/openneuro.ds004388.v1.0.0)
- Nierula B, et al. (2024). A multichannel electrophysiological approach to noninvasively and precisely record human spinal cord activity. *PLOS Biology*. [doi:10.1371/journal.pbio.3002828](https://doi.org/10.1371/journal.pbio.3002828)
- Cruccu G, Aminoff MJ, Curio G, et al. (2008). Recommendations for the clinical use of somatosensory-evoked potentials. *Clinical Neurophysiology*, 119(8), 1705-1719.

## Licence

Code: [MIT](LICENSE). The ds004388 dataset is shared by its authors under CC0.
