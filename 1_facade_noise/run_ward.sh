#!/bin/bash
# usage: run_ward.sh 13114   (municipality code of one ward of Tokyo: downloads its PLATEAU buildings and computes the façade noise at 4 m)
cd "$(dirname "$0")/.."; R=$PWD
W=$1; B=$R/work/plateau; D=$R/data/plateau/wards
mkdir -p $D $B/w/$W; [ -s $D/${W}_bldg.parquet ] && exit 0
cd $B
[ -s w/$W/bldg.parquet ] || { curl -sL --retry 4 -m 3000 -o w/$W/citygml.zip https://api.plateauview.mlit.go.jp/datacatalog/citygml/$W-latest/citygml.zip && python3 -I $R/1_facade_noise/parse_bldg.py w/$W/citygml.zip w/$W/bldg.parquet > w/$W/parse.log 2>&1 && rm -f w/$W/citygml.zip; }
python3 $R/1_facade_noise/shield2.py w/$W/bldg.parquet w/$W/out > w/$W/shield.log 2>&1 && cp w/$W/out_bldg.parquet $D/${W}_bldg.parquet && tail -1 w/$W/shield.log
