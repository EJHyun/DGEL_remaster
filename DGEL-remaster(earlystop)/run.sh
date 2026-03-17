#!/bin/bash

: '
$ ./run.sh wikipedia DGEL 100 0
$ ./run.sh mooc DGEL 50 0
$ ./run.sh lastfm DGEL 100 0
$ ./run.sh douban_movie DGEL 200 0
$ ./run.sh yoochoose DGEL 100 0
$ ./run.sh amazon_video DGEL 100 0
'

dataset=$1
model=$2
sample_length=$3
gpu=$4

python main.py --dataset $dataset --model $model --sample_length $sample_length --epochs 100 --gpu $gpu >> ./log/${dataset}_${model}.log

python test.py --dataset $dataset --model $model --sample_length $sample_length --gpu $gpu

python alert.py --script "${dataset}_${model}"