# ByteguardAI — DeepMalDetector Web UI

ByteguardAI is a Flask web application for static analysis of Windows Portable Executable (PE) files, such as `.exe` and `.dll` files. It extracts features from an uploaded file and evaluates them with pretrained machine-learning models. The application analyzes files without executing them.

## Features

- Upload a PE file for analysis.
- Extract byte 4-gram frequencies, PE imports, disassembly sequences, and 64 × 64 byte-image features.
- Use pretrained CNN, sequence, and import-classification models to produce a prediction.
- Browse the bundled dataset through the web interface.

## Requirements

- 64-bit Python 3.10
- A recent Git version with SHA-256 repository support (tested with Git 2.49.0)
- Git LFS (the `dllf_encoder_part_0.h5` model is stored with Git LFS)

## Setup on Windows

Run these commands in PowerShell:

```powershell
git lfs install
git clone https://github.com/keerthirdd11/ByteguardAI.git
Set-Location .\ByteguardAI
git lfs pull

py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

If PowerShell blocks the activation script, open Command Prompt and activate with:

```bat
.venv\Scripts\activate.bat
```

## Run

From the repository root, with the virtual environment active:

```powershell
python wsgi.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Project layout

```text
ByteguardAI/
|-- .gitattributes                 Git LFS rule for the large encoder
|-- .gitignore                     Ignores local environments and runtime files
|-- Dockerfile                     Container image configuration
|-- Procfile                       WSGI process configuration
|-- QUICK_SETUP.txt                Short setup notes
|-- README.md                      Project overview and setup guide
|-- requirements.txt               Python dependencies
|-- runtime.txt                    Python runtime declaration
|-- train_models.py                Model training utilities
|-- wsgi.py                        WSGI entry point
|-- dm/
|   |-- extract_features.py        PE feature extraction
|   |-- load_data.py               Dataset loading helpers
|   |-- load_model.py              Model loading and prediction helpers
|   |-- main.py                    Flask application and routes
|   |-- dataset/
|   |   |-- DataSetFiles/CSVFiles/original/
|   |   |   |-- 4-grams.csv
|   |   |   |-- dlls.csv
|   |   |   |-- functions.csv
|   |   |   |-- opcodes.csv
|   |   |   `-- strings.csv
|   |   `-- DescriptionFiles/
|   |       `-- DataSetHeader.json
|   |-- models/
|   |   |-- Core/
|   |   |   |-- cnn64.h5
|   |   |   |-- func_dll_fnn.h5
|   |   |   |-- grams_fnn.h5
|   |   |   |-- grams_fnn_beta_1.h5
|   |   |   `-- sequencer.h5
|   |   |-- encoders/
|   |   |   |-- dllf_encoder_part_0.h5  (Git LFS)
|   |   |   |-- grams_columns_parts.json
|   |   |   `-- grams_encoder_part_*.h5
|   |   |-- analysis.json           Generated analysis output (gitignored)
|   |   `-- file_should_exist.txt   Model directory placeholder
|   |-- static/
|   |   |-- assets/
|   |   |   |-- css/
|   |   |   |-- fonts/
|   |   |   |   |-- flaticon/
|   |   |   |   |-- fontawesome/
|   |   |   |   |-- simple-line-icons/
|   |   |   |   `-- summernote/
|   |   |   |-- img/
|   |   |   |   |-- examples/
|   |   |   |   |-- flags/
|   |   |   |   `-- productimg/
|   |   |   |-- js/
|   |   |   |   |-- core/
|   |   |   |   `-- plugin/
|   |   |   |       |-- bootstrap-notify/
|   |   |   |       |-- chart.js/
|   |   |   |       |-- chart-circle/
|   |   |   |       |-- datatables/
|   |   |   |       |-- jquery-scrollbar/
|   |   |   |       |-- jquery-ui-1.12.1.custom/
|   |   |   |       |-- jquery-ui-touch-punch/
|   |   |   |       |-- jquery.sparkline/
|   |   |   |       |-- jqvmap/
|   |   |   |       |   `-- maps/continents/
|   |   |   |       |-- sweetalert/
|   |   |   |       `-- webfont/
|   |   |   |-- js-plus/            Application-specific JavaScript
|   |   |   `-- sass/
|   |   |       `-- atlantis/
|   |   |           |-- components/
|   |   |           `-- plugins/
|   |   |-- exemg/                   Example images
|   |   `-- img-plus/
|   |-- templates/
|   |   `-- app/
|   |       |-- index.html
|   |       |-- scanpage.html
|   |       `-- tables/
|   |           `-- datatables.html
|   `-- transferedFiles/
|       `-- .gitkeep                 Runtime uploads are not committed
```

## Uploads and storage

Uploaded files are stored locally in `dm/transferedFiles` while the application processes them. That folder is excluded from GitHub; uploaded samples are not included in the repository. The app does not automatically remove processed uploads, so delete them when they are no longer needed. The `.gitkeep` file preserves the empty folder in a fresh clone.

## Safety and limitations

This is a research/demo project. Treat uploaded files as untrusted, and only analyze files you are authorized to inspect. Predictions are informational and should not be treated as a definitive security verdict. Do not expose the upload endpoint to the public internet without adding appropriate authentication, upload limits, and retention controls.
