#!/bin/sh
# macOS / Linux setup: python virtual environment, dependencies and .env file.
# Usage, from the repository folder: sh setup.sh
set -e
cd "$(dirname "$0")"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env: open it and paste your Riot API key after RIOT_API_KEY="
else
    echo ".env already exists, left unchanged."
fi
echo "Done. Activate the environment with: . .venv/bin/activate"
