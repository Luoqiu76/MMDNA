#!/usr/bin/env bash
set -euo pipefail

DATA_REPO="${DATA_REPO:-/data1/ytshi/GeneExp}"
PROXY_URL="${PROXY_URL:-http://127.0.0.1:7890}"

INCLUDE_PATHS=(
  # "hg38/hg38.ml.fa"
  # "hg38/hg38.ml.fa.fai"
  # "hg38_blacklist_dict_v1.pkl"
  # "hg38_includelist_dict.pkl"
  # "promo_enhan_inter/CRISPRi-FlowFISH_Fulco2019/41588_2019_538_MOESM3_ESM.xlsx"
  "promo_enhan_inter/RNA_seq/57epigenomes.RPKM.pc"
  # "promo_enhan_inter/GM12878_DNase_ENCFF020WZB_2kb_4DNFI1UEG1HD_promoter_enhancer_encoding.h5"
  # "promo_enhan_inter/GM12878_DNase_ENCFF020WZB_hic_4DNFI1UEG1HD_1MB_ABC_nominated/DNase_ENCFF020WZB_Neighborhoods/GeneList.txt"
  # "promo_enhan_inter/GM12878_DNase_ENCFF020WZB_hic_4DNFI1UEG1HD_1MB_ABC_nominated/Gene_enhancer_links/EnhancerPredictionsAllPutative.txt.gz"
  # "promo_enhan_inter/GM12878_K562_18377_gene_expr_fromXpresso.csv"
  # "promo_enhan_inter/H3K27ac/GM12878/ENCFF798KYP.bigWig"
  # "promo_enhan_inter/DNase-seq/GM12878/ENCFF960FMM.bigWig"
  # "promo_enhan_inter/DNase-seq/GM12878/peaks/peaks_bigWig/macs3.bigWig"
  # "promo_enhan_inter/HiC/GM12878/hic_feat_chr*.h5"
)

if ! command -v git >/dev/null 2>&1; then
  echo "git not found" >&2
  exit 1
fi

if [[ ! -d "${DATA_REPO}/.git" ]]; then
  echo "GeneExp repo not found at: ${DATA_REPO}" >&2
  exit 1
fi

join_by_comma() {
  local IFS=","
  echo "$*"
}

INCLUDE_SPEC="$(join_by_comma "${INCLUDE_PATHS[@]}")"

echo "GeneExp repo: ${DATA_REPO}"
echo "Proxy: ${PROXY_URL}"
echo "Files/patterns to download:"
printf '  - %s\n' "${INCLUDE_PATHS[@]}"

if [[ -n "${PROXY_URL}" ]]; then
  CMD=(
    git
    -c "http.proxy=${PROXY_URL}"
    -c "https.proxy=${PROXY_URL}"
    -C "${DATA_REPO}"
    lfs
    pull
    --include="${INCLUDE_SPEC}"
  )
else
  CMD=(
    git
    -C "${DATA_REPO}"
    lfs
    pull
    --include="${INCLUDE_SPEC}"
  )
fi

echo
echo "Running command:"
printf '  %q' "${CMD[@]}"
echo
echo

"${CMD[@]}"

