#!/bin/bash

mkdir -p output

./build/final_project --image images/camera.pgm output/camera
./build/final_project --image images/brick.pgm output/brick
./build/final_project --image images/chelsea.pgm output/chelsea