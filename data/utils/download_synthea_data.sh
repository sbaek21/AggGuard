#!/usr/bin/env bash
# Generate Synthea patients (CSV tables + free-text clinical notes for the SAME patients) into data/synthea/output/.
# Needs Java 17+ (macOS: brew install openjdk@17). Run from anywhere:
#   bash data/utils/download_synthea_data.sh          # 500 patients (default)
#   bash data/utils/download_synthea_data.sh 1000     # another population size
set -e
N="${1:-500}"
cd "$(dirname "$0")/.."    # data/
mkdir -p synthea && cd synthea
[ -f synthea.jar ] || curl -fL -o synthea.jar \
  https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
rm -rf output
"${JAVA:-java}" -jar synthea.jar -s 42 -cs 42 -p "$N" \
  --exporter.baseDirectory ./output/ \
  --exporter.csv.export true \
  --exporter.clinical_note.export true \
  --exporter.fhir.export false \
  --exporter.hospital.fhir.export false \
  --exporter.practitioner.fhir.export false \
  Massachusetts
echo "patients: $(($(wc -l < output/csv/patients.csv) - 1))   note files: $(ls output/notes | wc -l)"
