# 🌿 MoodGuide AI - My ArvyaX Assignment

## What's this about?

I built this to solve the ArvyaX challenge - take messy journal entries + some metadata and figure out:
- What's the user's emotional state? 
- How intense is it (1-5 scale)?
- What should they do next? (breathing exercise, rest, deep work, etc.)
- When should they do it? (right now, tonight, etc.)
- And importantly - am I sure about this prediction?

Real-world stuff - short texts like "ok" or "tired", missing sleep data, conflicting signals.

## How I approached it

Kept it simple but effective. No crazy deep learning (wouldn't run on phones anyway).

**Core idea**:
1. Extract useful features from text + metadata
2. Train RandomForest models (worked great for this data)
3. Use rules to turn predictions into actions
4. Add uncertainty flags (better safe than giving bad advice)

**What worked well**:
- `energy/stress ratio` was killer feature
- Simple keyword matching for emotions
- Uncertainty handling caught most edge cases

## Tech I used

- **RandomForest** from scikit-learn (state classification + intensity regression)
- Basic pandas for data cleaning  
- Custom rules for "what/when" decisions
- No external APIs - all local as required

Total model size ended up tiny (~200KB), runs fast.

## Quick setup & run

```bash
# Install basics
pip install pandas scikit-learn numpy

# Make data folder and add CSVs
mkdir data
# Download train.csv, test.csv from Google Sheets to data/

# Run it!
python main.py