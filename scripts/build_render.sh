#!/usr/bin/env bash
set -euo pipefail

python -m pip install -r requirements-app.txt

python -c 'import os, nltk; nltk.download("stopwords", download_dir=os.environ["NLTK_DATA"], raise_on_error=True)'
