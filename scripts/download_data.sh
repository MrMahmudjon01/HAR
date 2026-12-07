#!/usr/bin/env bash
# Datasetlarni yuklab olish (~1,3 GB). Har birining litsenziyasi README'da.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/extra/{motionsense,wisdm,hhar}

echo "1/4 UCI HAR"
curl -L -o data/uci_har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
(cd data && unzip -oq uci_har.zip && unzip -oq "UCI HAR Dataset.zip" && rm -rf __MACOSX "UCI HAR Dataset.zip" uci_har.zip)

echo "2/4 MotionSense"
curl -L -o data/extra/motionsense/A_DeviceMotion_data.zip \
  "https://github.com/mmalekzadeh/motion-sense/raw/master/data/A_DeviceMotion_data.zip"

echo "3/4 WISDM 2019"
curl -L -o data/extra/wisdm/wisdm.zip \
  "https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"

echo "4/4 HHAR"
curl -L -o data/extra/hhar/hhar.zip \
  "https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip"

echo "Tayyor. Tekshirish: ls data/"
