#!/bin/bash
ScriptPath="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

function main()
{
  echo "[INFO] The sample starts to run"

  cd $ScriptPath/../out
  ./main
}

main
