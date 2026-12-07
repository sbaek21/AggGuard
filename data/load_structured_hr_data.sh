set -e
curl -fL -o hr.zip https://www.kaggle.com/api/v1/datasets/download/rhuebner/human-resources-data-set
unzip -o -q hr.zip && rm hr.zip
ls
