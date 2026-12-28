#!/usr/bin/env bash
# Download the Kaggle HR dataset into data/, where load_kaggle_hr.py expects it.
set -e
cd "$(dirname "$0")/.."
curl -fL -o hr.zip https://www.kaggle.com/api/v1/datasets/download/rhuebner/human-resources-data-set
unzip -o -q hr.zip && rm hr.zip
ls
