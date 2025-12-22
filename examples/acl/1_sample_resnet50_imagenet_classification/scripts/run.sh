#!/bin/bash
script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

function main()
{
  echo "[INFO] The sample starts to run"

  cd $script_path/../out
  ./main
}

main
