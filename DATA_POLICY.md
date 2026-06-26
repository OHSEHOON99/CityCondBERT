# Data and Artifact Policy

This repository contains source code, documentation, and lightweight figures for CityCondBERT.

The official challenge dataset is distributed through the Zenodo record:

https://doi.org/10.5281/zenodo.15313913

The record is publicly visible, but the files are restricted-access challenge data. Download data from Zenodo only if you have access and follow the dataset terms.

Keep these generated or restricted artifacts outside git:

- raw or processed challenge data
- trained checkpoints such as `.pth`, `.pt`, `.ckpt`, `.onnx`, and `.safetensors`
- prediction CSVs and metric tables
- W&B run directories
- generated logs and local config files

If a trained model or curated example result should be shared, publish it deliberately through a release or external archive with clear provenance, licensing, and usage notes.
