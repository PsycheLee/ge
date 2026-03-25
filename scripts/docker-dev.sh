#!/bin/bash
# GE Docker 开发环境快速启动脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查 Docker 是否安装
check_docker() {
    if ! command -v docker &> /dev/null; then
        log_error "Docker 未安装，请先安装 Docker"
        exit 1
    fi

    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose 未安装，请先安装 Docker Compose"
        exit 1
    fi

    log_info "Docker 环境检查通过"
}

# 构建镜像
build_image() {
    log_info "开始构建 Docker 镜像..."
    cd "${PROJECT_ROOT}"
    docker-compose build
    log_info "镜像构建完成"
}

# 启动容器
start_container() {
    log_info "启动开发容器..."
    cd "${PROJECT_ROOT}"
    docker-compose up -d
    log_info "容器已启动"
}

# 进入容器
enter_container() {
    log_info "进入开发容器..."
    docker exec -it ge-dev-env bash
}

# 停止容器
stop_container() {
    log_info "停止开发容器..."
    cd "${PROJECT_ROOT}"
    docker-compose down
    log_info "容器已停止"
}

# 显示帮助信息
show_help() {
    cat << EOF
GE Docker 开发环境管理脚本

用法: $0 [命令]

命令:
  build       构建 Docker 镜像
  start       启动开发容器
  stop        停止开发容器
  enter       进入开发容器
  restart     重启开发容器
  status      查看容器状态
  logs        查看容器日志
  clean       清理容器和镜像
  help        显示此帮助信息

示例:
  $0 build        # 构建镜像
  $0 start        # 启动容器
  $0 enter        # 进入容器进行开发

快速开始:
  $0 build && $0 start && $0 enter
EOF
}

# 查看容器状态
show_status() {
    log_info "容器状态:"
    docker-compose ps
}

# 查看容器日志
show_logs() {
    docker-compose logs -f
}

# 清理
clean() {
    log_warn "即将清理容器和镜像，是否继续？(y/N)"
    read -r response
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        log_info "停止并删除容器..."
        docker-compose down
        log_info "删除镜像..."
        docker rmi ge-dev-env:latest 2>/dev/null || true
        log_info "清理完成"
    else
        log_info "取消清理"
    fi
}

# 主逻辑
main() {
    check_docker

    case "${1:-help}" in
        build)
            build_image
            ;;
        start)
            start_container
            ;;
        stop)
            stop_container
            ;;
        enter)
            enter_container
            ;;
        restart)
            stop_container
            start_container
            ;;
        status)
            show_status
            ;;
        logs)
            show_logs
            ;;
        clean)
            clean
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            log_error "未知命令: $1"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
