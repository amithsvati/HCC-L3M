# HCC-L3M

Code for: Viswanath A, Kumar SE, Amruthavarshini N, et al. Performance of open-source large language models for hepatocellular carcinoma treatment recommendations: a prospective comparison with multidisciplinary team decisions. *Journal of Clinical and Experimental Hepatology* 2026. https://doi.org/10.1016/j.jceh.2026.104022

HCC-L3M runs language models on a hospital's own server and compares their treatment recommendations with multidisciplinary team (MDT) decisions. Use it with your own models, patients and guideline. Patient data, model outputs, model weights and guideline text are not included.

| File | Purpose |
|---|---|
| `app.py` | Builds the case summaries, runs the four prompting tiers and saves the recommendations |
| `analysis.R` | Scoring and statistical analysis |
| `input_template.csv` | Column headers of the patient file |
| `guideline_template.json` | Structure of the guideline file |
| `requirements.txt` | Python packages |

## 1. Install

You need Python 3.11, R 4.3 or later and a model server: [Ollama](https://ollama.com), with or without Open WebUI.

```bash
pip install -r requirements.txt
Rscript -e 'install.packages("irr")'
```

## 2. Settings

At the top of `app.py`, replace the placeholders:

```python
SERVER_URL = "http://<SERVER_ADDRESS>:8080"
API_KEY = "<YOUR_API_KEY>"
MODELS = {
    "<model_name>": {"ollama_tag": "<tag_on_your_server>", "display_name": "<label>", "concise": False},
}
```

Add one line per model. Do not commit your key. The study settings (temperature 0, seed 42) are already in place.

The prompts describe a tertiary care centre in India and refer to the EASL and BCLC guidelines. Edit them in `app.py` (`HCCPromptBuilder` and `MultiStepRAG`) if your setting or guideline differs.

## 3. Patient file

A REDCap export in CSV format, with labels, using the headers in `input_template.csv`.

- Each patient has two rows with the same `Study ID`: `Pre-MDT Assessment` and `Post-MDT Assessment` in `Event Name`. The app merges them.
- Checkbox columns (`choice=...`) contain `Checked` or `Unchecked`.
- Empty cells are shown to the models as "Not documented".
- Use these names for the MDT recommendations: `Resection`, `Transplantation`, `Ablation`, `TACE`, `TARE`, `SBRT`, `Systemic therapy`, `Best supportive care`, `Continue surveillance`. Names are compared exactly, including capital letters.

| Study ID | Event Name | Age | Sex | ECOG performance status | CTP score | ... |
|---|---|---|---|---|---|---|
| `<ID>` | Pre-MDT Assessment | `<years>` | `<Male/Female>` | `<0-4>` | `<5-15>` | |

| Study ID | Event Name | Number of lesions | Size of largest lesion | BCLC stage | Primary MDT treatment recommendation | ... |
|---|---|---|---|---|---|---|
| `<ID>` | Post-MDT Assessment | `<n>` | `<cm>` | `<0/A/B/C/D>` | `<treatment>` | |

## 4. Guideline file and chunking (Tiers 3 and 4)

1. Copy `guideline_template.json` and fill it in from your guideline. Each entry in `clinical_scenarios` is one recommendation for one clinical situation. Group the entries by treatment.
2. Upload the file in the app. Each clinical scenario becomes one chunk holding its recommendation ID, treatment, scenario, eligibility criteria, contraindications, recommendation and guideline text.
3. The recommendation field is named `when_to_use_` plus the last word of the treatment key, for example `when_to_use_resection` for `surgical_resection`.
4. Chunks are embedded with `all-MiniLM-L6-v2` and stored in a local ChromaDB database. Tier 3 retrieves the 4 closest chunks and Tier 4 retrieves 5. Change `top_k` in `app.py` to use a different number.

## 5. Run

```bash
streamlit run app.py
```

Upload the guideline and patient files, choose the models and tiers, and press Start. The recommendations are saved in `results/`.

| Tier | Strategy |
|---|---|
| 1 | Zero-shot |
| 2 | Chain-of-thought |
| 3 | Retrieval-augmented generation (RAG) |
| 4 | Multi-step RAG: staging, retrieval, planning, safety check, formatting |

## 6. Analyse

```bash
Rscript analysis.R results/<your_results>.csv
```

| Output | Method |
|---|---|
| First-choice concordance (primary outcome) | Model first choice equals MDT first choice; Wilson 95% CI. No first choice counts as disagreement |
| NDCG@3 (secondary outcome) | Relevance 3, 2 and 1; ideal value set by the number of options the MDT recorded |
| No overlap, partial and perfect agreement | NDCG@3 of 0, between 0 and 1, and 1 |
| BCLC stage | Stage agreement, and concordance when the model's stage was correct or incorrect |
| Comparisons | Friedman test, Wilcoxon signed-rank tests with Bonferroni correction, chi-square with Cramer's V |

Optional inputs:

| Option | File | Adds |
|---|---|---|
| `--run2 <file>` | A second run with the same settings | Cohen's kappa, ICC and exact match rate |
| `--groups <file>` | `study_id` and one column per grouping, for example `treatment_naive` | Subgroup results |
| `--harm <file>` | `study_id`, `model`, `tier`, `harm` (`None`, `Mild-moderate` or `Severe`) | Expert harm ratings |

## Use

For research only. These models should not guide treatment without specialist oversight. Licence: MIT.
