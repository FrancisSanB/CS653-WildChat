# Mining Topics and Usage Patterns from WildChat on Windows

This project scans `allenai/WildChat`, clusters user prompts with TF-IDF and K-Means, compares K-Means with DBSCAN, and studies conversation topics, direct transitions, language switching, and unusual conversations.

## Setup

Keep the nine `_windows.ipynb` notebooks in one project folder. Start Jupyter from that folder, or set the **same** `PROJECT_DIR` in the setup cell of each notebook to an absolute Windows path. The default `PROJECT_DIR = None` uses Jupyter's current working directory. Outputs go into `data/`, `models/`, and `results/` beside the notebooks; there is no `RUN_NAME` or Google Drive mount.

Use one Jupyter Python environment for every notebook so that saved scikit-learn objects can be loaded consistently. Install the Python packages used by the notebooks (`numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `matplotlib`, `datasets`, and `lingua-language-detector`). Notebook 01 can install `datasets` if it is missing. To run 03, 04, and 08 on an NVIDIA GPU, install a **CUDA-enabled Windows PyTorch build in that same Jupyter kernel** using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then restart the kernel. For Notebook 09, `%pip install lingua-language-detector` in the kernel and restart it before running. Notebooks 05–07 and 09 run on CPU.

## Run in order

1. **[01 · Prepare WildChat](01_prepare_full_wildchat_windows.ipynb)** scans the source and writes compressed user-prompt shards. By default it scans all source records (`SOURCE_RECORD_LIMIT = None`), keeps English-labeled conversations (`ENGLISH_ONLY = True`), skips toxic conversations, and retains nonempty user turns. The record limit counts records *before* filtering. Set `SYNTHETIC = True` for an offline check.
2. **[02 · Fit TF-IDF](02_fit_tfidf_windows.ipynb)** samples up to 50,000 retained prompts, fits a vocabulary of up to 10,000 unigram and bigram features, and saves the vectorizer and sparse sample matrix.
3. **[03 · Cluster prompts](03_gpu_clustering_windows.ipynb)** fits K-Means and DBSCAN on the same sample of up to 8,000 nonzero TF-IDF prompts. It compares K-Means values `2, 8, 12, 20` and DBSCAN epsilon values `0.35, 0.50, 0.65`, then fits the selected K-Means K on up to 25,000 prompts. With `USE_GPU = True`, PyTorch CUDA handles batched K-Means updates and DBSCAN cosine-neighbor calculations; DBSCAN graph traversal runs on CPU. Set `USE_GPU = False` for a CPU run.
4. **[04 · Label the corpus](04_label_full_corpus_windows.ipynb)** transforms every retained prompt with the saved vectorizer, assigns a K-Means topic to nonzero vectors, and saves topic names and label shards. Prompts with no surviving TF-IDF terms receive topic `-1`. CUDA accelerates batched nearest-center prediction when `USE_GPU = True`; set it to `False` for sparse CPU prediction. Each completed label shard has a checkpoint for resuming.
5. **[05 · Mine conversation patterns](05_conversation_patterns_gsp_windows.ipynb)** counts adjacent topic transitions and mines ordered subsequences with GSP. It also produces two additional views: consecutive repeated topics collapsed, and the largest topic excluded. GSP subsequences **may skip turns**; adjacent transitions require consecutive original user turns. Each view reports its own eligible-conversation denominator.
6. **[06 · Evaluate and report](06_evaluate_and_report_windows.ipynb)** checks that the source, vectorizer, model, labels, and sequence results match; writes a summary; and creates topic and pattern charts.
7. **[07 · Detect unusual prompts](07_detect_unusual_windows.ipynb)** ranks assigned prompts by distance from their topic center and flags unusually long conversations and atypical topic transitions. It saves IDs, scores, and counts, without exporting prompt text.
8. **[08 · Clustering sensitivity](08_clustering_sensitivity_windows.ipynb)** is an optional experiment available **as soon as 03 finishes**. It compares `K = 20, 30, 40` across three initializations on the same 25,000 training rows. It evaluates clustering on 5,000 additional TF-IDF sample rows, measures silhouette on a fixed 1,500 of them, checks largest-cluster share and seed agreement, and plots DBSCAN coverage against assigned-row silhouette using 03's trials. `EXTRA_DBSCAN_EPS` is empty by default; additional epsilon fits are optional and can take time. This notebook saves experimental centers under `models/` and **does not replace** the main model or corpus labels. Set `USE_GPU = False` for CPU.
9. **[09 · Transitions, languages, and anomalies](09_transition_language_unusual_windows.ipynb)** runs **after 05**; it does not depend on 07 or 08. It analyzes direct topic-transition counts, conditional probabilities, and lift; samples approximately 8% of conversations for prompt-language detection and between-prompt language switches; and flags conversations by length, transition surprisal, or a detected language switch. The lift chart includes topic changes observed at least 100 times. Language-switch event exports include conversation and turn IDs for local review, not prompt text.

## Files and reruns

```text
project-folder/
├── 01_prepare_full_wildchat_windows.ipynb ... 09_transition_language_unusual_windows.ipynb
├── data/
│   ├── source_manifest.json
│   ├── prompts_<source_id>/part_0000.csv.gz ...
│   ├── label_manifest.json
│   └── labels_<model_id>/part_0000.csv.gz, stats_0000.npz ...
├── models/
│   ├── tfidf_manifest.json, vectorizer_<tfidf_id>.joblib, sample_<tfidf_id>.npz
│   ├── cluster_manifest.json, centers_<model_id>.npy
│   └── k_sensitivity_<tfidf_id>/centers_k*_seed*.npy
└── results/
    └── comparison, topic, sequence, language, sensitivity, and anomaly CSV/JSON/PNG files
```

Manifests in `data/` and `models/` identify the **current** source, TF-IDF fit, model, and labels. Source shards are organized by `source_id`; label shards by `model_id`. Prompt shards contain user text and should be kept private. Aggregate results and charts are under `results/`.

For a shorter data run, set `SOURCE_RECORD_LIMIT = 20000` in 01 and rerun the stages you want to evaluate. `SYNTHETIC = True` in 01 gives an offline pipeline check. If 01 is interrupted, restart its scan; it creates a new prompt-shard directory and updates `source_manifest.json` after a completed scan. Notebook 04 can resume completed label shards when the current source and model are unchanged. Refit downstream stages after changing the source, TF-IDF settings, or the main cluster model. In particular, changing 03's model requires rerunning 04–07 and 09, plus 08 if you want sensitivity results for the new model; changing 05 requires rerunning 06, 07, and 09. Notebook 08's experimental centers do not change the main model unless you deliberately adopt one and relabel the corpus.

To reduce memory or runtime, lower `COMPARISON_ROWS` in 03 (its DBSCAN neighbor search considers pairs of comparison prompts), `MAIN_TRAIN_ROWS` for its K-Means fit, or `PREDICT_BATCH_ROWS` in 04. Notebook 09's `LANGUAGE_SAMPLE_PERCENT` controls how many conversations undergo language detection. Keep configuration and source/model IDs with each exported result; rerunning a stage can replace its current manifest and report files.

## Interpreting the results

Report separately the number of source records scanned, conversations retained by filters, prompts retained, TF-IDF sample size, K-Means training size, comparison size, and eligible conversations for each sequence analysis. The main model labels every nonzero retained prompt; zero-feature prompts are unassigned. DBSCAN silhouette is calculated only on assigned comparison rows, so show **coverage beside silhouette**. The selected K-Means/DBSCAN shared-row table supports a direct comparison on the same scored prompts.

Notebook 08's held-out rows were excluded from K-Means *clustering* but were part of the 50,000-row sample used to fit the TF-IDF vocabulary and IDF. Interpret the score accordingly. K-Means cluster IDs can change across models; compare topic meanings before comparing transition IDs. GSP supports ordered subsequences that may skip turns, whereas 09's direct transitions use consecutive assigned user turns. Lift compares a destination's rate after a source topic with that destination's overall rate among direct transitions; it does not imply causality. The length and surprisal flags are exploratory percentile-based candidates.

The default run keeps English-labeled conversations. Notebook 09 detects languages on a deterministic prompt sample **within that filtered source**; it cannot establish the language distribution of all WildChat. It records uncertain or short prompts as `unknown` and measures switching *between* consecutive user prompts, not code switching within one prompt. To study WildChat across languages, rerun 01 with `ENGLISH_ONLY = False` and rebuild downstream artifacts; consider preserving WildChat's utterance-level language metadata in a future extraction.

## Notebook map

| Task | Windows notebook | Main outputs | Status |
| --- | --- | --- | --- |
| Scan WildChat and extract prompts | [01_prepare_full_wildchat_windows.ipynb](01_prepare_full_wildchat_windows.ipynb) | `data/source_manifest.json`, `data/prompts_<source_id>/` | Implemented |
| Fit the text representation | [02_fit_tfidf_windows.ipynb](02_fit_tfidf_windows.ipynb) | Vectorizer, sparse sample, `models/tfidf_manifest.json` | Implemented |
| Compare and fit clusters | [03_gpu_clustering_windows.ipynb](03_gpu_clustering_windows.ipynb) | Main centers, comparison tables, `models/cluster_manifest.json` | Implemented |
| Label prompts and discover topics | [04_label_full_corpus_windows.ipynb](04_label_full_corpus_windows.ipynb) | `data/labels_<model_id>/`, topic information | Implemented |
| Mine ordered topics and adjacent transitions | [05_conversation_patterns_gsp_windows.ipynb](05_conversation_patterns_gsp_windows.ipynb) | GSP tables, adjacent transitions, change-pattern summary | Implemented |
| Summarize the corpus and plot topics | [06_evaluate_and_report_windows.ipynb](06_evaluate_and_report_windows.ipynb) | Report summary, topic and pattern charts | Implemented |
| Rank unusual prompts and conversations | [07_detect_unusual_windows.ipynb](07_detect_unusual_windows.ipynb) | Prompt and conversation outlier tables | Implemented |
| Test K and DBSCAN sensitivity | [08_clustering_sensitivity_windows.ipynb](08_clustering_sensitivity_windows.ipynb) | K/seed trials and stability, DBSCAN coverage chart | Optional, implemented |
| Compare direct transitions, sampled languages, and flags | [09_transition_language_unusual_windows.ipynb](09_transition_language_unusual_windows.ipynb) | Lift and transition tables, language analysis, flagged conversations | Optional, implemented |
