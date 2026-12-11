#!/usr/bin/env bash
set -uo pipefail
timeout 3600 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh 3 /home/yschoi/gdna_ndb_runs/smoke 10 greedyhash:Flickr25k:binary greedyhash:Flickr25k:quaternary 
