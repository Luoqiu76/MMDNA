#!/usr/bin/env bash
set -euo pipefail

DATA_REPO="${DATA_REPO:-/data1/ytshi/GeneExp}"
PROXY_URL="${PROXY_URL:-http://127.0.0.1:7890}"
HF_PRIMARY_URL="${HF_PRIMARY_URL:-https://huggingface.co/}"
HF_MIRROR_URL="${HF_MIRROR_URL:-https://hf-mirror.com/}"
USE_HF_MIRROR="${USE_HF_MIRROR:-0}"
RETRY_SLEEP_SECONDS="${RETRY_SLEEP_SECONDS:-30}"
LOW_SPEED_LIMIT="${LOW_SPEED_LIMIT:-1}"
LOW_SPEED_TIME="${LOW_SPEED_TIME:-600}"
LFS_CONCURRENT_TRANSFERS="${LFS_CONCURRENT_TRANSFERS:-4}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-0}"  # 0 表示无限重试，直到全部完成
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROGRESS_DIR="${PROGRESS_DIR:-${SCRIPT_DIR}/tmp_k562_lfs_progress}"
MAX_MISSING_PRINT="${MAX_MISSING_PRINT:-12}"

log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$*"
}

die() {
  log "错误: $*"
  exit 1
}

join_by_comma() {
  local IFS=","
  echo "$*"
}

if ! command -v git >/dev/null 2>&1; then
  die "未找到 git"
fi

if ! git lfs version >/dev/null 2>&1; then
  die "未找到 git lfs"
fi

if [[ ! -d "${DATA_REPO}/.git" ]]; then
  die "GeneExp 仓库不存在: ${DATA_REPO}"
fi

mkdir -p "${PROGRESS_DIR}"

# ==== K562 必需文件 ====
REQUIRED_FILES=(
  "chr_length.json"
  "hg38/hg38.ml.fa"
  "hg38/hg38.ml.fa.fai"
  "hg38_blacklist_dict_v1.pkl"
  "hg38_includelist_dict.pkl"
  "promo_enhan_inter/RNA_seq/57epigenomes.RPKM.pc"
  "promo_enhan_inter/GM12878_K562_18377_gene_expr_fromXpresso.csv"
  "promo_enhan_inter/K562_DNase_ENCFF257HEE_2kb_4DNFITUOMFUQ_enhancer_promoter_encoding.h5"
  "promo_enhan_inter/K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated/DNase_ENCFF257HEE_Neighborhoods/GeneList.txt"
  "promo_enhan_inter/K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated/Gene_enhancer_links/EnhancerPredictionsAllPutative.txt.gz"
  "promo_enhan_inter/H3K27ac/K562/ENCFF465GBD.bigWig"
  "promo_enhan_inter/DNase-seq/K562/ENCFF414OGC.bigWig"
  "promo_enhan_inter/DNase-seq/K562/peaks/peaks_bigWig/macs3.bigWig"
)

for chr in {1..22} X; do
  REQUIRED_FILES+=("promo_enhan_inter/HiC/K562/hic_feat_chr${chr}.h5")
done

# ==== 分批下载规则 ====
BATCH_LABELS=(
  "共享基础文件"
  "K562 关系与编码文件"
  "K562 信号文件"
  "K562 HiC chr1-4"
  "K562 HiC chr5-8"
  "K562 HiC chr9-12"
  "K562 HiC chr13-16"
  "K562 HiC chr17-19"
  "K562 HiC chr20-22X"
)

BATCH_INCLUDES=(
  "chr_length.json,hg38/hg38.ml.fa,hg38/hg38.ml.fa.fai,hg38_blacklist_dict_v1.pkl,hg38_includelist_dict.pkl,promo_enhan_inter/RNA_seq/57epigenomes.RPKM.pc,promo_enhan_inter/GM12878_K562_18377_gene_expr_fromXpresso.csv"
  "promo_enhan_inter/K562_DNase_ENCFF257HEE_2kb_4DNFITUOMFUQ_enhancer_promoter_encoding.h5,promo_enhan_inter/K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated/DNase_ENCFF257HEE_Neighborhoods/*,promo_enhan_inter/K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated/Gene_enhancer_links/*"
  "promo_enhan_inter/H3K27ac/K562/ENCFF465GBD.bigWig,promo_enhan_inter/DNase-seq/K562/ENCFF414OGC.bigWig,promo_enhan_inter/DNase-seq/K562/peaks/peaks_bigWig/macs3.bigWig"
  "promo_enhan_inter/HiC/K562/hic_feat_chr1.h5,promo_enhan_inter/HiC/K562/hic_feat_chr2.h5,promo_enhan_inter/HiC/K562/hic_feat_chr3.h5,promo_enhan_inter/HiC/K562/hic_feat_chr4.h5"
  "promo_enhan_inter/HiC/K562/hic_feat_chr5.h5,promo_enhan_inter/HiC/K562/hic_feat_chr6.h5,promo_enhan_inter/HiC/K562/hic_feat_chr7.h5,promo_enhan_inter/HiC/K562/hic_feat_chr8.h5"
  "promo_enhan_inter/HiC/K562/hic_feat_chr9.h5,promo_enhan_inter/HiC/K562/hic_feat_chr10.h5,promo_enhan_inter/HiC/K562/hic_feat_chr11.h5,promo_enhan_inter/HiC/K562/hic_feat_chr12.h5"
  "promo_enhan_inter/HiC/K562/hic_feat_chr13.h5,promo_enhan_inter/HiC/K562/hic_feat_chr14.h5,promo_enhan_inter/HiC/K562/hic_feat_chr15.h5,promo_enhan_inter/HiC/K562/hic_feat_chr16.h5"
  "promo_enhan_inter/HiC/K562/hic_feat_chr17.h5,promo_enhan_inter/HiC/K562/hic_feat_chr18.h5,promo_enhan_inter/HiC/K562/hic_feat_chr19.h5"
  "promo_enhan_inter/HiC/K562/hic_feat_chr20.h5,promo_enhan_inter/HiC/K562/hic_feat_chr21.h5,promo_enhan_inter/HiC/K562/hic_feat_chr22.h5,promo_enhan_inter/HiC/K562/hic_feat_chrX.h5"
)

is_lfs_pointer() {
  local file="$1"
  if [[ ! -f "$file" ]]; then
    return 1
  fi
  LC_ALL=C dd if="$file" bs=128 count=1 2>/dev/null | tr -d '\000' | grep -qx 'version https://git-lfs.github.com/spec/v1'
}

missing_files() {
  local rel
  for rel in "${REQUIRED_FILES[@]}"; do
    local abs="${DATA_REPO}/${rel}"
    if [[ ! -f "$abs" ]]; then
      printf '%s\n' "$rel"
      continue
    fi
    if is_lfs_pointer "$abs"; then
      printf '%s\n' "$rel"
    fi
  done
}

count_missing_files() {
  missing_files | wc -l
}

print_missing_summary() {
  local missing=()
  mapfile -t missing < <(missing_files)
  local count="${#missing[@]}"
  local done_count=$(( ${#REQUIRED_FILES[@]} - count ))

  if [[ "${count}" -eq 0 ]]; then
    log "所有 K562 必需文件都已就绪。(${done_count}/${#REQUIRED_FILES[@]})"
    return 0
  fi

  log "当前完成 ${done_count}/${#REQUIRED_FILES[@]}，仍缺少 ${count} 个文件。"
  local limit="${MAX_MISSING_PRINT}"
  if [[ "${count}" -lt "${limit}" ]]; then
    limit="${count}"
  fi

  if [[ "${limit}" -gt 0 ]]; then
    log "以下是仍缺失的前 ${limit} 个文件："
    local i
    for ((i=0; i<limit; i++)); do
      printf '  - %s\n' "${missing[$i]}"
    done
    if [[ "${count}" -gt "${limit}" ]]; then
      log "其余缺失文件省略显示。"
    fi
  fi
  return 1
}

start_progress_tailer() {
  local progress_file="$1"
  touch "${progress_file}"
  tail -n 0 -F "${progress_file}" 2>/dev/null | while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    log "LFS进度 ${line}"
  done &
  TAILER_PID=$!
}

stop_progress_tailer() {
  if [[ -n "${TAILER_PID:-}" ]]; then
    kill "${TAILER_PID}" >/dev/null 2>&1 || true
    wait "${TAILER_PID}" 2>/dev/null || true
    TAILER_PID=""
  fi
}

run_checkout_refresh() {
  git -C "${DATA_REPO}" checkout -- "${REQUIRED_FILES[@]}" >/dev/null 2>&1 || true
  git -C "${DATA_REPO}" lfs checkout >/dev/null 2>&1 || true
}

run_lfs_pull_once() {
  local mode="$1"
  local label="$2"
  local include_spec="$3"
  local progress_file="${PROGRESS_DIR}/$(date -u +%Y%m%d_%H%M%S)_$(echo "${label}" | tr ' /' '__').progress"

  local -a cmd=(
    git
    -c "lfs.concurrenttransfers=${LFS_CONCURRENT_TRANSFERS}"
    -c "http.lowSpeedLimit=${LOW_SPEED_LIMIT}"
    -c "http.lowSpeedTime=${LOW_SPEED_TIME}"
    -c "http.proxy="
    -c "https.proxy="
  )

  if [[ "${USE_HF_MIRROR}" == "1" ]]; then
    cmd+=(
      -c "url.${HF_MIRROR_URL}.insteadof=${HF_PRIMARY_URL}"
    )
  fi

  if [[ "${mode}" == "proxy" ]]; then
    cmd+=(
      -c "http.proxy=${PROXY_URL}"
      -c "https.proxy=${PROXY_URL}"
    )
  fi

  cmd+=(
    -C "${DATA_REPO}"
    lfs
    pull
    "--include=${include_spec}"
  )

  log "开始下载分组：${label}，模式=${mode}"
  log "进度文件：${progress_file}"
  printf '  %q' "${cmd[@]}"
  printf '\n'

  TAILER_PID=""
  start_progress_tailer "${progress_file}"

  local rc=0
  if ! env \
    -u http_proxy \
    -u https_proxy \
    -u HTTP_PROXY \
    -u HTTPS_PROXY \
    -u ALL_PROXY \
    -u all_proxy \
    GIT_LFS_PROGRESS="${progress_file}" \
    "${cmd[@]}"; then
    rc=$?
  fi

  stop_progress_tailer

  if [[ "${rc}" -ne 0 ]]; then
    log "分组 ${label} 下载失败，退出码=${rc}"
    return "${rc}"
  fi

  run_checkout_refresh
  log "分组 ${label} 下载结束"
  return 0
}

attempt=0
log "GeneExp 仓库: ${DATA_REPO}"
log "HuggingFace 主地址: ${HF_PRIMARY_URL}"
log "HuggingFace 镜像: ${HF_MIRROR_URL}"
log "是否启用镜像: ${USE_HF_MIRROR}"
log "代理地址: ${PROXY_URL:-<空>}"
log "LFS 并发数: ${LFS_CONCURRENT_TRANSFERS}"
log "重试间隔: ${RETRY_SLEEP_SECONDS}s"
log "最大尝试次数: ${MAX_ATTEMPTS} (0 表示无限)"
log "K562 目标文件数: ${#REQUIRED_FILES[@]}"
log "下载分组数: ${#BATCH_LABELS[@]}"

while true; do
  if print_missing_summary; then
    log "K562 所需数据下载完成。"
    exit 0
  fi

  attempt=$((attempt + 1))
  if [[ "${MAX_ATTEMPTS}" -gt 0 && "${attempt}" -gt "${MAX_ATTEMPTS}" ]]; then
    die "达到最大尝试次数 ${MAX_ATTEMPTS}，但仍有文件缺失"
  fi

  log "第 ${attempt} 轮下载开始"

  local_success=1
  for i in "${!BATCH_LABELS[@]}"; do
    before_missing="$(count_missing_files)"
    label="${BATCH_LABELS[$i]}"
    include_spec="${BATCH_INCLUDES[$i]}"

    if [[ -n "${PROXY_URL}" ]]; then
      if ! run_lfs_pull_once proxy "${label}" "${include_spec}"; then
        log "分组 ${label} 的代理下载失败，切换直连重试"
        if ! run_lfs_pull_once direct "${label}" "${include_spec}"; then
          local_success=0
          log "分组 ${label} 的直连下载也失败，本轮提前结束"
          break
        fi
      fi
    else
      if ! run_lfs_pull_once direct "${label}" "${include_spec}"; then
        local_success=0
        log "分组 ${label} 的直连下载失败，本轮提前结束"
        break
      fi
    fi

    after_missing="$(count_missing_files)"
    downloaded=$(( before_missing - after_missing ))
    log "分组 ${label} 结束后，剩余缺失 ${after_missing} 个；本分组新增完成 ${downloaded} 个"

    if [[ "${after_missing}" -eq 0 ]]; then
      log "K562 所需数据下载完成。"
      exit 0
    fi
  done

  if print_missing_summary; then
    log "K562 所需数据下载完成。"
    exit 0
  fi

  if [[ "${local_success}" -eq 1 ]]; then
    log "本轮所有分组已执行完，但文件仍未齐全；${RETRY_SLEEP_SECONDS}s 后继续"
  else
    log "本轮中途失败；${RETRY_SLEEP_SECONDS}s 后继续"
  fi
  sleep "${RETRY_SLEEP_SECONDS}"
done
