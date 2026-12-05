# WildChat: Mining Topics and Conversation Patterns

A data mining class project that uses real-world human–AI conversations to discover common user topics, cluster semantically similar prompts, and analyze conversation behavior using unsupervised learning and sequential pattern mining.

## 1. Project objectives

- Cluster user prompts using TF-IDF and Sentence-BERT representations.
- Discover common topics automatically using BERTopic.
- Analyze topic persistence, starting topics, conversation lengths, and frequent topic sequences using PrefixSpan.
- Compare clustering methods using quantitative metrics and visualizations.

## 2. Dataset

Source: [Allen AI — WildChat](https://huggingface.co/datasets/allenai/WildChat)

The project samples English-language conversations and extracts user messages while preserving conversation IDs and user-turn order. Empty prompts and conversations flagged as toxic are excluded in preprocessing. Repeated prompts are retained so that conversation patterns remain intact.

Start with 2,000 conversations for a quick test, then increase to 20,000 for the main experiment. Use the same sample and random seed for all methods. Follow the dataset's access and licensing requirements, and avoid publishing raw prompts or personal information.

## 3. Project structure

```text
Wildchat/
├── 01_data_preparation.ipynb
├── 02_text_embeddings.ipynb
├── 03_clustering.ipynb
├── 04_topic_discovery.ipynb
├── 05_conversation_patterns.ipynb
├── 06_evaluation.ipynb
├── requirements.txt
├── data/
├── embeddings/
└── results/
```

The folders `data`, `embeddings`, and `results` contain generated outputs.

## 4. Installation (Windows / VS Code)

### Prerequisites

- Python 3.11
- VS Code with the Python and Jupyter extensions
- Internet access for the initial dataset and pretrained model downloads
- NVIDIA GPU (optional; recommended for faster embedding generation)
- 16 GB RAM or more recommended

Open the project folder in VS Code and run the following commands in PowerShell from the project root.

### Step 1 — Create a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the following session-only setting and retry, where permitted by your computer's policy:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Alternatively, use Command Prompt and run `.venv\Scripts\activate.bat`.

### Step 2 — Install packages

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The project's GPU environment uses PyTorch 2.7.1 with CUDA 11.8 and torchvision 0.22.1. If `requirements.txt` pins the `+cu118` builds, include the PyTorch package index:

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

For a CPU-only machine, remove the `+cu118` suffixes from the torch and torchvision pins in a separate copy of the requirements file, then install matching CPU builds from the [PyTorch installation page](https://pytorch.org/get-started/previous-versions/).

### Step 3 — Select the notebook kernel

Open any notebook, click **Select Kernel** in the upper-right corner, and select `.venv\Scripts\python.exe`.

Verify the environment in a notebook cell:

```python
import sys
import torch

print(sys.executable)
print(torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

### Step 4 — Create output folders

Run this from the project root in a notebook cell:

```python
from pathlib import Path

for folder in ['data', 'embeddings', 'results']:
    Path(folder).mkdir(exist_ok=True)

print(Path.cwd())
```

Confirm the current directory is the project root before running the notebooks.

## 5. Run the notebooks in order

Each notebook runs independently: variables are not inherited from previous notebooks. Run all cells from top to bottom and complete each notebook before starting the next. The notebooks communicate through saved files.

| Notebook | Main purpose | Saved output |
| --- | --- | --- |
| 01 | Data preparation and exploratory analysis | `data/processed_prompts.parquet` |
| 02 | Feature extraction | `embeddings/tfidf_features.npz`, `embeddings/sbert_embeddings.npy` |
| 03 | Clustering experiments | `data/clustered_prompts.parquet` |
| 04 | Topic discovery | `data/topic_labeled_prompts.parquet`, `results/topic_information.csv` |
| 05 | Conversation patterns | Sequence statistics and PrefixSpan patterns (notebook output) |
| 06 | Final evaluation | `results/clustering_evaluation.csv`, `results/conversation_patterns.csv` |

### Notebook 01 — Data preparation

1. Set `SEED = 42` and `NUM_CONVERSATIONS = 20000` (or 2000 for testing).
2. Load `allenai/WildChat` using Hugging Face Datasets and stream the shuffled training split.
3. Filter the conversations and extract user prompts.
4. Preserve `conversation_id`, `user_turn`, and `prompt` for each retained message.
5. Save the processed prompts as Parquet and inspect conversation-length and prompt-length statistics.

**Check:** The output file exists, contains nonempty prompts, and includes all three required columns. The number of prompts may be larger than the number of conversations.

### Notebook 02 — Text embeddings

1. Load the processed Parquet file.
2. Generate TF-IDF features using unigrams and bigrams with up to 10,000 features.
3. Load the pretrained `all-MiniLM-L6-v2` Sentence-BERT model.
4. Generate normalized semantic embeddings, using `device='cuda'` if CUDA works, otherwise `device='cpu'`. Start with batch size 32 on a GPU.
5. Save both representations to disk. No model training is required.

**Check:** Both feature matrices have the same number of rows as the processed prompts. Sentence-BERT produces 384 features per prompt. Keep the original row order unchanged in all notebooks.

### Notebook 03 — Clustering

1. Load the original processed prompts and the saved feature matrices.
2. Run TF-IDF + K-Means as a baseline.
3. Run Sentence-BERT + K-Means using the same initial cluster count (20).
4. Compare different K values (10, 15, 20, 30, 40, 50) using silhouette scores.
5. Run UMAP + HDBSCAN on Sentence-BERT embeddings as an additional exploratory method.
6. Save prompt-level cluster assignments in `clustered_prompts.parquet`.

**Check:** The dataframe includes `tfidf_cluster`, `sbert_cluster`, and `hdbscan_cluster`. HDBSCAN can assign `-1` to unclustered prompts.

### Notebook 04 — Topic discovery

1. Load the clustered prompts and Sentence-BERT embeddings.
2. Fit BERTopic using the precomputed embeddings. BERTopic uses dimensionality reduction, density-based clustering, and class-based TF-IDF to identify topic keywords.
3. Inspect the topic table using `get_topic_info()` and keywords using `get_topic(topic_id)`.
4. Visualize topic frequency, keywords, and hierarchy.
5. Save the `topic` column and topic information table.

**Check:** Each prompt has a topic label. Topic `-1` means an unassigned prompt. BERTopic topic IDs are distinct from the independent cluster IDs generated in Notebook 03.

### Notebook 05 — Conversation pattern mining

1. Load the topic-labeled prompts.
2. Sort by `conversation_id` and `user_turn`, then group each conversation into an ordered topic sequence.
3. Analyze conversation length, starting topics, and single-topic versus multi-topic conversations.
4. Exclude unassigned topics for the main sequential mining analysis and report the retained coverage.
5. Apply PrefixSpan to sequences with at least two assigned prompts. Start with 2% minimum support and pattern lengths 2–4.
6. Inspect repeated-topic and topic-switching patterns separately. Replace IDs with names from `topic_information.csv` for interpretation.

For example, `[0, 0, 3]` is a conversation containing two prompts on topic 0 followed by one on topic 3. PrefixSpan finds ordered subsequences, not necessarily adjacent turns. Support is the number of eligible conversations containing a pattern divided by the total number of eligible conversations.

**Check:** The sequence order is preserved and the support denominator is documented. Removing `-1` can conceal unknown intermediate topics, so avoid claiming that all mined subsequences are direct transitions.

### Notebook 06 — Evaluation

1. Load the topic-labeled prompts, embeddings, and topic information.
2. Compare TF-IDF + K-Means, Sentence-BERT + K-Means, and BERTopic using common evaluation features.
3. Report silhouette score, Davies–Bouldin index, Calinski–Harabasz index, number of clusters, and percentage of outliers.
4. Generate UMAP plots, topic frequency charts, topic persistence charts, and frequent sequence charts.
5. Save the final evaluation and conversation pattern tables as CSV files.

| Metric | Interpretation |
| --- | --- |
| Silhouette score | Higher generally indicates more cohesive and separated clusters |
| Davies–Bouldin index | Lower generally indicates better cluster separation |
| Calinski–Harabasz index | Higher generally indicates stronger separation relative to within-cluster variation |
| Outlier percentage | Measures how much data the method leaves unassigned |

When comparing methods, report coverage and note that BERTopic excludes outliers while K-Means assigns every prompt. For an additional fair comparison, evaluate all methods on the same subset retained by BERTopic. Inspect topic keywords manually for interpretability; internal clustering metrics do not measure semantic accuracy directly.

## 6. Re-running experiments

- Changing the dataset, sample size, or order: rerun notebooks 01–06.
- Changing embeddings: rerun notebooks 02–06.
- Changing clustering parameters: rerun notebook 03 and any affected downstream analysis.
- Changing BERTopic parameters: rerun notebooks 04–06.
- Changing pattern support or visualizations: rerun notebook 05 or 06 as appropriate.

Use saved intermediate files to avoid repeating expensive embedding calculations.

## 7. Troubleshooting

| Problem | Solution |
| --- | --- |
| `df is not defined` | Load the required Parquet file at the start of the notebook. |
| `FileNotFoundError` | Check the current working directory, create output folders, and run the previous notebook to generate the missing file. |
| CUDA not available | Verify the selected kernel and PyTorch build; use CPU if necessary. |
| Kernel crashes during embeddings | Test GPU matrix multiplication in the terminal; if it fails, switch the embedding model to CPU and investigate the driver/PyTorch environment separately. |
| VS Code notebook will not open | Try Developer: Reload Window, then restart VS Code. |
| Dependency conflicts | Run `python -m pip check` and install the pinned versions from the requirements file in a fresh environment. |

GPU computation test:

```powershell
python -c "import torch; x=torch.randn(1024,1024,device='cuda'); print((x @ x).shape)"
```

## 8. Reproducibility and Git

Keep the notebooks, requirements file, README, and aggregate results in version control. Do not commit the virtual environment, secrets, model caches, or raw conversation data. Generated embeddings can be large and should be regenerated locally rather than committed.

Suggested `.gitignore` entries:

```gitignore
.venv/
.ipynb_checkpoints/
__pycache__/
.env
data/
embeddings/
```

To export the exact complete environment for reproducibility, run:

```powershell
python -m pip freeze | Set-Content -Encoding ascii requirements-lock.txt
```

## 9. References

- [WildChat dataset](https://huggingface.co/datasets/allenai/WildChat)
- [Sentence-BERT model: all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [BERTopic](https://maartengr.github.io/BERTopic/)
- [Scikit-learn clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [PrefixSpan](https://pypi.org/project/prefixspan/)
