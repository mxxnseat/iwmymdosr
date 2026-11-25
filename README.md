# What it does?

I believe it is better to show once

https://github.com/user-attachments/assets/91d93944-4673-4b45-8b50-a2940a2cd2b3

But diving to the techical details, this is a U-net model project to play osu, the model generates a heatmaps and in post-processing using threshold generate an output position.

# Prerequisetes
This project uses a uv package manager so install it first

# Dataset

You can run

```sh
$ uv run src/iwmymdosr/dataset/osu/scrapper/scrapper.py # to download beatmapsets and replays
$ uv run src/iwmymdosr/dataset/video.py # to generate videos and audio files to build a datasets. Note you need a danser-cli
$ uv run src/iwmymdosr/dataset/datasets/main.py # generate a torch shards for further learning
```
# Model training

```sh
$ uv run src/iwmymdosr/model/main.py # Unfortunatly you need to manually go to the code and set dataset path
```

# Inference

```sh
$ uv run src/iwmymdosr/iwmymdosr/main.py # Starts trained model. Unfortunatly you need to manually go to the code and set model path
```
