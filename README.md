# sparse-adv-on-mllms

Sparse adversarial attacks on multimodal large language models (MLLMs). This is the project for **CS 594**.

## Installation

1. Download the data from Google Drive. It contains the subset we used: POPE QA and COCO images.
2. Unzip it, then run the install script.

```bash
git clone https://github.com/HamedHematian/sparse-adv-on-mllms
cd sparse-adv-on-mllms
chmod +x install.sh
./install.sh
gdown 19Lgn85gOZyrm9NTGxvpOQkgoLkc3_Hu-
unzip cs594_data.zip
mkdir CS594_LOGS
```

## Usage

To run validation and testing for an optimizer, run the matching `search_{optimizer}.py` script.

Supported optimizers: `ista`, `fista`, `subgrad`, `pgd`, `pgd_l1`.

```bash
python search_fista.py
```

## Repository Structure

| Path | Description |
|------|-------------|
| `search_{optimizer}.py` | Runs validation and testing on the data for the chosen optimizer. |
| `CS594/pgd.py` | Class implementing the sparse attack. |
| `CS594/image_processing.py` | Converts pixels to tokens and back. Also has visualization utilities. |
| `CS594/eval.py` | Evaluation code. |
| `CS594/generic.py` | Generic helper functions. |
| `CS594/data_utils.py`, `CS594/encode_utils.py` | Load and process the data. |
| `CS594/utils.py` | Miscellaneous utilities. |
| `CS594/main.py` | Main functions for the hyperparameter search and testing. |
| `CS594/plot_utils.py` | Plotting functions used in the report and presentation. |
| `CS594/case_studies.ipynb` | Notebook for the case studies. |
| `CS594/results.ipynb` | Notebook for analyzing the results. |
| `CS594/GIFT/` | code for the GIFT paper |
| `CS594_LOGS/` | Saved results for the different methods. |

