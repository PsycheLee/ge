#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# Perform monitor for cann/air

current_path=$(dirname "$(readlink -f ${BASH_SOURCE[0]})")
origin_path=$(pwd)
DEPLOY_RES_PATH=""
function get_deploy_res_path() {
  if [[ -n "$HELPER_RES_FILE_PATH" ]]; then
    resource_file=${HELPER_RES_FILE_PATH}/resource.json
  else
    resource_file=${current_path}/../conf/resource.json
  fi

  if [[ -f ${resource_file} ]]; then
    deploy_res_path=$(grep -Po 'deployResPath[" :]+\K[^"]+' ${resource_file})
  fi

  if [[ -z ${deploy_res_path} ]]; then
    deploy_res_path=${current_path}/../../../latest
  fi
  DEPLOY_RES_PATH=${deploy_res_path}
}

function get_client_connection() {
  get_deploy_res_path
  client_file=${DEPLOY_RES_PATH}/runtime/deploy_res/client.json
  if [[ -f "$client_file" ]]; then
    cat "$client_file"
  fi
  return 0
}

DEPLOYER_DAEMON_SUB_PROCESS_LIST=()
function get_deployer_daemon_sub_process() {
  DEPLOYER_DAEMON_SUB_PROCESS_LIST=()
  deployer_daemon_pid=$(pidof deployer_daemon)
  if [[ -z ${deployer_daemon_pid} ]]; then
    return;
  fi
  tsd_daemon_pid=$(pidof tsdaemon)
  if [[ -z ${tsd_daemon_pid} ]]; then
    deployer_daemon_sub_pids=$(pgrep -P ${deployer_daemon_pid})
  else
    deployer_daemon_sub_pids=$(pgrep -P ${deployer_daemon_pid} | grep -v ${tsd_daemon_pid})
  fi
  DEPLOYER_DAEMON_SUB_PROCESS_LIST=(${deployer_daemon_sub_pids// /})
}

TSDAEMON_START_BY_PM=1
function check_tsdaemon_start_by_pm() {
  if [[ $TSDAEMON_START_BY_PM -eq 0 ]]; then
    return;
  fi
  tsd_daemon_pid=$(pidof tsdaemon)
  if [[ -z ${tsd_daemon_pid} ]]; then
    return;
  fi
  deployer_daemon_pid=$(pidof deployer_daemon)
  if [[ -z ${deployer_daemon_pid} ]]; then
    return;
  fi
  tsd_daemon_ppid=$(ps -o ppid= $tsd_daemon_pid | awk '{print $1}')
  if [[ -z ${tsd_daemon_ppid} ]]; then
    return;
  fi
  if [[ "${tsd_daemon_ppid}" == "${deployer_daemon_pid}" ]]; then
    TSDAEMON_START_BY_PM=0
  fi
}

function check_proc_exist() {
  count=$(ps -ef|grep -w aicpu_scheduler | grep -v grep | wc -l)
  if [[ $count -gt 0 ]]; then
    echo "Process aicpu_schedule exist."
    return 1
  fi

  get_deployer_daemon_sub_process
  if [[ ${#DEPLOYER_DAEMON_SUB_PROCESS_LIST[*]} -gt 0 ]]; then
    proc_name=$(ps -p ${DEPLOYER_DAEMON_SUB_PROCESS_LIST[0]} -o comm=)
    echo "Process ${proc_name} exist."
    return 1
  fi

  check_tsdaemon_start_by_pm
  if [[ $TSDAEMON_START_BY_PM -eq 0 ]]; then
    count=$(ps -ef|grep -w tsdaemon | grep -v grep | wc -l)
    if [[ $count -gt 0 ]]; then
      echo "Process tsdaemon exist."
      return 1
    fi
  fi

  count=$(ps -ef|grep -w deployer_daemon | grep -v grep | wc -l)
  if [[ $count -gt 0 ]]; then
    echo "Process deployer_daemon exist."
    return 1
  fi
  return 0
}

function stop() {
  echo "Stopping process."
  check_tsdaemon_start_by_pm
  ps -ef | grep deployer_daemon | grep -v grep | awk '{print $2}' | xargs -r kill
  ps -ef | grep sub_deployer | grep -v grep | awk '{print $2}' | xargs -r kill
  ps -ef | grep queue_schedule | grep -v grep | awk '{print $2}' | xargs -r kill
  ps -ef | grep aicpu_scheduler | grep -v grep | awk '{print $2}' | xargs -r kill
  ps -ef | grep udf_executor | grep -v grep | awk '{print $2}' | xargs -r kill
  get_deploy_res_path
  deploy_res_path=${DEPLOY_RES_PATH}/runtime/deploy_res/
  [ -d "$deploy_res_path" ] && rm -rf "$deploy_res_path"/*
  check_proc_exist
  if [[ "$?" -eq 0 ]]; then
    echo "Process stoped."
    return 0
  fi
  result=1;
  cnt=0
  while [[ $result -gt 0 && $cnt -lt 4 ]]
  do
    echo "Waiting for the process to end."
    sleep 10s
    check_proc_exist
    result=$?
    let cnt++
  done
  if [[ $result -eq 0 ]]; then
    echo "Process stoped."
    return 0;
  fi
  echo "Retry stop process."
  ps -ef | grep -w aicpu_scheduler | grep -v grep | awk '{print $2}' | xargs kill -9
  get_deployer_daemon_sub_process
  for proc in "${DEPLOYER_DAEMON_SUB_PROCESS_LIST[@]}"; do
    kill -9 ${proc}
  done
  if [[ $TSDAEMON_START_BY_PM -eq 0 ]]; then
    ps -ef | grep -w tsdaemon | grep -v grep | awk '{print $2}' | xargs kill -9
  fi
  ps -ef | grep -w deployer_daemon | grep -v grep | awk '{print $2}' | xargs kill -9
  sleep 10
  check_proc_exist
  if [[ "$?" -eq 0 ]]; then
    echo "Process stoped."
    return 0
  fi
  echo "Process stop failed."
  return 1
}

function start() {
  check_proc_exist
  if [[ "$?" -gt 0 ]]; then
    echo "Process exist."
    return 1
  fi

  get_deploy_res_path
  deploy_res_path="${DEPLOY_RES_PATH}/runtime/deploy_res/"
  if [ $(id -u) -eq 0 ]; then
    if sudo -u HwHiAiUser [ ! -x "${DEPLOY_RES_PATH}" ]; then
      echo "User HwHiAiUser does not have execute permission on dir ${DEPLOY_RES_PATH}."
      return 1;
    fi
  else
    if [ ! -x "${DEPLOY_RES_PATH}" ]; then
      echo "Does not have execute permission on dir ${DEPLOY_RES_PATH}."
      return 1;
    fi
  fi

  if [ ! -d "$deploy_res_path" ]; then
    if [ ! -d "${DEPLOY_RES_PATH}/runtime" ]; then
      mkdir "${DEPLOY_RES_PATH}/runtime"
      # CustAiCpuUser need access sub dir, so group add permission.
      chmod 710 "${DEPLOY_RES_PATH}/runtime"
      chown -Pf HwHiAiUser:HwHiAiUser "${DEPLOY_RES_PATH}/runtime"
    fi
    mkdir "$deploy_res_path"
  fi
  # CustAiCpuUser need access sub dir, so group add permission.
  chmod 710 "$deploy_res_path"
  chown -RPf HwHiAiUser:HwHiAiUser "$deploy_res_path"

  # aicpu_scheduler thread need access $HOME dir, change $HOME from root to ~HwHiAiUser
  env HOME=~HwHiAiUser $current_path/deployer_daemon
  return 0
}

function status() {
  proc_deployer_daemon_number=$(ps -ef | grep -w deployer_daemon | grep -v grep | wc -l)
  if [[ $proc_deployer_daemon_number -le 0 ]]
  then
    echo "Process deployer_daemon does not exist."
    cd $origin_path
    return 1
  fi
  check_tsdaemon_start_by_pm;
  proc_tsdaemon_number=$(ps -ef | grep -w tsdaemon | grep -v grep | wc -l)
  if [[ $TSDAEMON_START_BY_PM -eq 0 && $proc_tsdaemon_number -le 0 ]]
  then
    echo "Process tsdaemon does not exist."
    cd $origin_path
    return 1
  fi
  proc_deployer_daemon_status=$(ps -efl | grep deployer_daemon | grep -v grep | awk '{print $2}')
  if [[ "$proc_deployer_daemon_status" == "Z" ]] || [[ "$proc_deployer_daemon_status" == "D" ]] || [[ "$proc_deployer_daemon_status" == "T" ]]
  then
    echo "Process deployer_daemon is in abnormal state $proc_deployer_daemon_status."
    cd $origin_path
    return 1
  fi
  if [[ $TSDAEMON_START_BY_PM -eq 0 ]]; then
    proc_tsdaemon_status=$(ps -efl | grep tsdaemon | grep -v grep | awk '{print $2}')
    if [[ "$proc_tsdaemon_status" == "Z" ]] || [[ "$proc_tsdaemon_status" == "D" ]] || [[ "$proc_tsdaemon_status" == "T" ]]
    then
      echo "Process tsdaemon is in abnormal state $proc_tsdaemon_status."
      cd $origin_path
      return 1
    fi
  fi
  get_client_connection

  deployer_daemon_pid=$(pidof deployer_daemon)
  ip_port=$(netstat -nlp | grep ${deployer_daemon_pid} | awk '{print $4}')
  timeout 10s curl ${ip_port} > /dev/null 2>&1
  curl_ret=$?
  RET_TIMEOUT=124
  if [[ "${curl_ret}" == "${RET_TIMEOUT}" ]]; then
    echo "${ip_port} no response."
    return 1
  fi
}

cd $current_path
if [[ -n "$2" ]]
then
  export HELPER_RES_FILE_PATH="$2"
fi

if [[ "$1" == "status" ]]
then
  status
  if [[ "$?" -eq 0 ]]; then
    exit 0
  fi
  exit 1
elif [[ "$1" == "start" ]]
then
  start
  if [[ "$?" -eq 0 ]]; then
    exit 0
  fi
  exit 1
elif [[ "$1" == "stop" ]]
then
  stop
  if [[ "$?" -eq 0 ]]; then
    exit 0
  fi
  exit 1
else
  echo "invalid input command."
fi

cd $origin_path
