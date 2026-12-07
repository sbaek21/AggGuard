#!/usr/bin/env bash
# Download the Kaggle Enron email dataset (~360 MB zip, ~1.4 GB CSV) into data/enron/. Run from anywhere: bash data/utils/download_enron_data.sh
set -e
cd "$(dirname "$0")/.."    # data/
mkdir -p enron
curl -fL -o enron.zip https://www.kaggle.com/api/v1/datasets/download/wcukierski/enron-email-dataset
unzip -o -q enron.zip -d enron && rm enron.zip
ls -lh enron
