#!/usr/bin/env bash
# Voci che dicono «Ehi Tuzu» (positivi) e parole simili che non devono svegliare il Pod (negativi).
# Ogni giro scrive 0.wav, 1.wav… nella sua cartella: poi si mettono insieme con un prefisso.
set -euo pipefail
N=${CAMPIONI:-4000}
mkdir -p voci giri positivi negativi

scarica() { [ -f "voci/$2" ] || wget -q -O "voci/$2" "$1"; }
scarica 'https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt' libritts.pt
[ -f voci/libritts.pt.json ] || cp "${PYTHONPATH%%:*}/models/en_US-libritts_r-medium.pt.json" voci/libritts.pt.json
for v in it/it_IT/paola/medium/it_IT-paola-medium it/it_IT/riccardo/x_low/it_IT-riccardo-x_low; do
  b=$(basename $v)
  scarica "https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx?download=true" $b.onnx
  scarica "https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx.json?download=true" $b.onnx.json
done

gira() { # cartella, testo, quanti, modello, altro…
  local dir=$1 testo=$2 quanti=$3 modello=$4; shift 4
  python -m piper_sample_generator "$testo" --model "voci/$modello" --max-samples "$quanti" --output-dir "giri/$dir" "$@"
}

# Tante voci diverse (inglesi, ma la parola si scrive come si pronuncia).
GEN="--batch-size 50 --max-speakers 800 --length-scales 0.8 0.95 1.1 1.25 --noise-scales 0.6 0.8 --noise-scale-ws 0.7 0.9"
gira p_hey "hey too zoo" $((N*3/10)) libritts.pt $GEN
gira p_ay "ay too zoo" $((N*2/10)) libritts.pt $GEN
gira p_heyt "hey tuzu" $((N*2/10)) libritts.pt $GEN
gira p_ei "eh-ee too-zoo" $((N*1/10)) libritts.pt $GEN
# Voci italiane, a velocità diverse.
IT="--length-scales 0.75 0.9 1.0 1.15 1.3 --noise-scales 0.5 0.667 0.85 --noise-scale-ws 0.6 0.8 1.0"
gira p_it1 "Ehi Tuzu" $((N/10)) it_IT-paola-medium.onnx $IT
gira p_it2 "Ehi, Tuzu!" $((N/20)) it_IT-paola-medium.onnx $IT
gira p_it3 "Ehi Tuzu" $((N/20)) it_IT-riccardo-x_low.onnx $IT

# Quasi uguali, ma non sono il nome.
NEG_IT=("Ehi tu" "E tu?" "Tutto su" "Ehi Luca" "Ehi zio" "Tu sì" "Lucio" "Tazza su" "E chi lo sa" "Tuffo" "Ehi Gesù" "Gesù" "Ehi tutti" "Due zucche")
i=0
for t in "${NEG_IT[@]}"; do
  gira n_it$i "$t" 40 it_IT-paola-medium.onnx $IT
  gira n_ir$i "$t" 20 it_IT-riccardo-x_low.onnx $IT
  i=$((i+1))
done
NEG_EN=("hey you" "hey two" "hey zoo" "too soon" "hey Lou" "hey Sue" "today" "tuesday" "hey Susie" "do you")
i=0
for t in "${NEG_EN[@]}"; do
  gira n_en$i "$t" 80 libritts.pt $GEN
  i=$((i+1))
done

for d in giri/*; do
  n=$(basename $d)
  case $n in p_*) dest=positivi ;; *) dest=negativi ;; esac
  for f in $d/*.wav; do mv "$f" "$dest/${n}_$(basename $f)"; done
done
echo "positivi: $(ls positivi | wc -l), negativi: $(ls negativi | wc -l)"
