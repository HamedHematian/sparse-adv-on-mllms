#!/bin/bash

libs=("git" "unzip" "wget" "vim")

py_libs=("torch==2.4.1+cu121"
         "transformers==4.57.1"
         "diffusers==0.35.2"
         "torchvision==0.19.1+cu121"
         "datasets==4.3.0"
         "seaborn==0.13.2"
         "gradio"
         "einops"
         "scikit-image==0.25.2"
         "tqdm"
         "pillow"
         "nltk"
         "accelerate==1.11.0"
         "scikit-learn==1.7.2"
         "inflect"
         "pycocotools"
         "gdown")

echo 'Acquire::ForceIPv4 "true";' | tee /etc/apt/apt.conf.d/99force-ipv4

apt update

for lib in "${libs[@]}"; do
    apt install -y "$lib"
done

# Python packages
for py_lib in "${py_libs[@]}"; do
    yes | pip install "$py_lib"
done

python -c "import nltk; [nltk.download(p, download_dir='/root/nltk_data', raise_on_error=True) for p in ['cmudict', 'wordnet', 'punkt_tab', 'averaged_perceptron_tagger_eng']]"

apt-get update && apt-get install -y libgl1
apt-get install -y libglib2.0-0

pip install inflection
pip install "huggingface-hub<1.0"
pip install spacy
python -m spacy download en_core_web_sm
pip install qwen-vl-utils
python -m spacy download en_core_web_lg
pip install openai
pip install --upgrade 'brotli>=1.2.0'
