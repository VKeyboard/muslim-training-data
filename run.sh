#!/bin/bash
export HF_TOKEN="$1"
curl -sL -H "Accept: application/vnd.github.raw" "https://api.github.com/repos/VKeyboard/muslim-training-data/contents/export_cpu2.py?ref=main" -o t.py
grep -q "m-q6k-full" t.py && python t.py
