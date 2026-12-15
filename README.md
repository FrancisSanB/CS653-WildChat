# WildChat full-source analysis on Colab

This project scans the original `allenai/WildChat` dataset, fits a TF-IDF vocabulary and a K-Means model on random prompt samples, then assigns topics to every usable retained prompt. It compares K-Means and DBSCAN on the same sample of up to 8,000 prompts using cuML and mines conversation patterns with GSP.

## Run in order

1. Extract the ZIP and upload the six notebooks to Google Colab. Keep the same `RUN_NAME` in the first code cell of every notebook. The default is `full_v1`. Approve the Google Drive mount when prompted.
2. Run **01** on a CPU runtime. It scans the full source by default and writes prompt shards to Drive. The default filters keep English-labeled conversations, exclude conversations flagged as toxic, and retain nonempty user prompts. The total number of scanned source records and remaining conversations will differ. If Hugging Face requires credentials, authenticate with your approved Hugging Face account before loading the dataset.
3. Run **02** on CPU. It fits the vocabulary and IDF on a random sample of up to 50,000 retained prompts.
4. Run **03** with an **L4 GPU**. In Colab, use **Runtime → Change runtime type** and choose **L4 GPU** if offered. The GPU setup checks cuML and installs it if missing. If it installs cuML, restart the session and rerun Notebook 03. K-Means and DBSCAN fit the same comparison prompts. A separate K-Means model fits up to 25,000 sampled prompts using the selected number of clusters.
5. Run **04** with an **L4 GPU**. It applies the trained K-Means model in batches. TF-IDF transformation runs on CPU and assigning the nearest cluster center runs on GPU. Completed shards are checkpointed on Drive. If CuPy is missing, run Notebook 03's GPU setup cell in this session.
6. Run **05** and **06** on CPU. Notebook 05 mines GSP subsequences and counts adjacent transitions. Notebook 06 summarizes the source scan, full-corpus results, and sample comparison.

## Files and reruns

Inputs, model files, and intermediate outputs go to `MyDrive/WildChat_Colab/<RUN_NAME>/`. Aggregate CSVs, PNG charts and the report summary are in `results/`. Prompt shards contain raw user text. Keep them private.

For a shorter live test, use a different RUN_NAME in all notebooks and set `SOURCE_RECORD_LIMIT = 20000` in Notebook 01. Use `None` for the full source. Set `SYNTHETIC = True` for an offline pipeline check. Set `USE_GPU = False` in Notebooks 03 and 04 for a CPU fallback. Keep the same notebook environment across stages that load the saved scikit-learn TF-IDF model.

If Notebook 01 is interrupted, restart it from the beginning. Notebook 04 resumes automatically when its model and RUN_NAME are the same. Rerun downstream stages after changing source, vocabulary or clustering settings. Use a new RUN_NAME to keep separate experiments. If the GPU runs low on memory in Notebook 03, reduce `COMPARISON_ROWS` and `MAIN_TRAIN_ROWS`. If assigning topics runs low on memory in Notebook 04, reduce `PREDICT_BATCH_ROWS`.

When reporting the experiment, distinguish the total source records scanned, retained filtered conversations, the model fitting samples, the comparison sample, and the conversations eligible for GSP. The K-Means coverage in the comparison table is measured over the nonzero TF-IDF comparison rows. The separate full-corpus report includes zero-feature prompts as unassigned.

| Task | Code file in the inspected repository | Status |
| --- | --- | --- |
| Sample WildChat and extract user prompts | [01_data_preparation.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/01_data_preparation.ipynb) | Implemented for English conversations |
| Cluster prompts | [02_text_embeddings.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/02_text_embeddings.ipynb), [03_clustering.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/03_clustering.ipynb) | Implemented |
| Discover common topics | [04_topic_discovery.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/04_topic_discovery.ipynb) | Implemented |
| Describe conversation patterns | [05_conversation_patterns.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/05_conversation_patterns.ipynb), [06_evaluation.ipynb](https://github.com/FrancisSanB/CS653-WildChat/blob/main/06_evaluation.ipynb) | Implemented |
| Mine ordered topic sequences | Notebooks 05 and 06 | Implemented with PrefixSpan |
| Count **direct** topic transitions | Proposed `07_usage_extensions.ipynb` | Missing from the inspected GitHub version |
| Compare languages and detect language switching | Proposed `07_usage_extensions.ipynb` | Missing; Notebook 01 filters out non-English conversations |
| Flag unusual conversations | Proposed `07_usage_extensions.ipynb` | Optional extension; missing from the inspected version |