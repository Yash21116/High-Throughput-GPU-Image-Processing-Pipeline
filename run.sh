#!/bin/bash
set -e

mkdir -p include data/input data/output results

# 1. Download stb_image headers if not already present
if [ ! -f include/stb_image.h ]; then
    curl -sL https://raw.githubusercontent.com/nothings/stb/master/stb_image.h -o include/stb_image.h
    curl -sL https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h -o include/stb_image_write.h
fi

# 2. Download sample USC SIPI images if data/input is empty
if [ -z "$(ls -A data/input)" ]; then
    echo "Downloading sample images from USC SIPI database..."
    curl -sL https://sipi.usc.edu/database/download.php?vol=misc\&img=4.2.03 -o data/input/mandrill.tiff
    curl -sL https://sipi.usc.edu/database/download.php?vol=misc\&img=4.2.04 -o data/input/lena.tiff
    curl -sL https://sipi.usc.edu/database/download.php?vol=misc\&img=4.2.07 -o data/input/peppers.tiff
    curl -sL https://sipi.usc.edu/database/download.php?vol=aerials\&img=2.2.01 -o data/input/aerial_1024.tiff
fi

# 3. Compile and Execute while logging hardware & console output
echo "=== GPU HARDWARE INFO ===" > results/execution_log.txt
nvidia-smi >> results/execution_log.txt
echo -e "\n=== COMPILATION ===" >> results/execution_log.txt
make 2>&1 | tee -a results/execution_log.txt

echo -e "\n=== EXECUTION BENCHMARK ===" >> results/execution_log.txt
./image_pipeline 2>&1 | tee -a results/execution_log.txt