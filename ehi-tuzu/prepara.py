# Suoni di sottofondo, stanze e le «impronte» (spettrogrammi) che il modello impara.
# Segue il quaderno di microWakeWord (kahrendt/microWakeWord, notebooks/basic_training_notebook.ipynb).
import os
import subprocess
from pathlib import Path

import datasets
import numpy as np
import scipy.io.wavfile
import yaml
from mmap_ninja.ragged import RaggedMmap
from tqdm import tqdm

from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.clips import Clips
from microwakeword.audio.spectrograms import SpectrogramGeneration


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def salva(rows, out, key=lambda r: r["audio"]["path"].split("/")[-1], rows_key=False):
    os.makedirs(out, exist_ok=True)
    for row in tqdm(rows):
        if rows_key:
            i, row = row
            name = f"{i:05d}.wav"
        else:
            name = key(row).rsplit(".", 1)[0] + ".wav"
        scipy.io.wavfile.write(os.path.join(out, name), 16000, (row["audio"]["array"] * 32767).astype(np.int16))


if not os.path.exists("mit_rirs"):
    salva(datasets.load_dataset("davidscripka/MIT_environmental_impulse_responses", split="train", streaming=True), "mit_rirs")

if not os.path.exists("audioset_16k"):
    # AudioSet ora sta in file parquet scritti con una libreria più nuova: si leggono a mano.
    import io

    import librosa
    import pyarrow.parquet as pq
    import soundfile

    sh("wget -q -O audioset.parquet https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train/09.parquet")
    os.makedirs("audioset_16k")
    tab = pq.read_table("audioset.parquet", columns=["audio"])
    fatti = 0
    for i, a in enumerate(tqdm(tab.column("audio").to_pylist())):
        try:
            x, sr = soundfile.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=True)
        except Exception as e:
            print("salto", i, e)
            continue
        x = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=16000)
        scipy.io.wavfile.write(f"audioset_16k/{i:05d}.wav", 16000, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        fatti += 1
    print("audioset:", fatti, "suoni")
    del tab
    os.remove("audioset.parquet")

if not os.path.exists("fma_16k"):
    os.makedirs("fma", exist_ok=True)
    sh("wget -q -O fma/fma_xs.zip https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/fma_xs.zip")
    sh("cd fma && unzip -q fma_xs.zip && rm fma_xs.zip")
    ds = datasets.Dataset.from_dict({"audio": [str(i) for i in Path("fma/fma_small").glob("**/*.mp3")]})
    salva(ds.cast_column("audio", datasets.Audio(sampling_rate=16000)), "fma_16k")
    sh("rm -rf fma")

augmenter = Augmentation(
    augmentation_duration_s=3.2,
    augmentation_probabilities={
        "SevenBandParametricEQ": 0.1,
        "TanhDistortion": 0.1,
        "PitchShift": 0.15,
        "BandStopFilter": 0.1,
        "AddColorNoise": 0.15,
        "AddBackgroundNoise": 0.75,
        "Gain": 1.0,
        "RIR": 0.5,
    },
    impulse_paths=["mit_rirs"],
    background_paths=["fma_16k", "audioset_16k"],
    background_min_snr_db=-5,
    background_max_snr_db=10,
    min_jitter_s=0.195,
    max_jitter_s=0.205,
)


def impronte(cartella, uscita):
    clips = Clips(input_directory=cartella, file_pattern="*.wav", max_clip_duration_s=None, remove_silence=False, random_split_seed=10, split_count=0.1)
    for split, nome, rip, slide in (("training", "train", 2, 10), ("validation", "validation", 1, 10), ("testing", "test", 1, 1)):
        out = os.path.join(uscita, split)
        if os.path.exists(os.path.join(out, "wakeword_mmap")):
            continue
        os.makedirs(out, exist_ok=True)
        spec = SpectrogramGeneration(clips=clips, augmenter=augmenter, slide_frames=slide, step_ms=10)
        RaggedMmap.from_generator(out_dir=os.path.join(out, "wakeword_mmap"), sample_generator=spec.spectrogram_generator(split=nome, repeat=rip), batch_size=100, verbose=True)


impronte("positivi", "impronte_positivi")
impronte("negativi", "impronte_negativi")

if not os.path.exists("negative_datasets"):
    os.makedirs("negative_datasets")
    for f in ["dinner_party.zip", "dinner_party_eval.zip", "no_speech.zip", "speech.zip"]:
        sh(f"wget -q -O negative_datasets/{f} https://huggingface.co/datasets/kahrendt/microwakeword/resolve/main/{f}")
        sh(f"unzip -q negative_datasets/{f} -d negative_datasets && rm negative_datasets/{f}")

passi = int(os.environ.get("PASSI", "10000"))
feat = lambda d, w, truth, trunc="random": {"features_dir": d, "sampling_weight": w, "penalty_weight": 1.0, "truth": truth, "truncation_strategy": trunc, "type": "mmap"}
config = {
    "window_step_ms": 10,
    "train_dir": "trained_models/ehi_tuzu",
    "features": [
        feat("impronte_positivi", 2.0, True, "truncate_start"),
        feat("impronte_negativi", 2.0, False, "truncate_start"),
        feat("negative_datasets/speech", 10.0, False),
        feat("negative_datasets/dinner_party", 10.0, False),
        feat("negative_datasets/no_speech", 5.0, False),
        feat("negative_datasets/dinner_party_eval", 0.0, False, "split"),
    ],
    "training_steps": [passi],
    "positive_class_weight": [1],
    "negative_class_weight": [20],
    "learning_rates": [0.001],
    "batch_size": 128,
    "time_mask_max_size": [0],
    "time_mask_count": [0],
    "freq_mask_max_size": [0],
    "freq_mask_count": [0],
    "eval_step_interval": 500,
    "clip_duration_ms": 1500,
    "target_minimization": 0.9,
    "minimization_metric": None,
    "maximization_metric": "average_viable_recall",
}
with open("training_parameters.yaml", "w") as f:
    yaml.dump(config, f)
print("pronto", flush=True)
