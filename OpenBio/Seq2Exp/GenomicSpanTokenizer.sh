DATA_ROOT=${1}
Cell_Type=${2:-GM12878}

if [ -z "$DATA_ROOT" ]; then
    echo "Error: DATA_ROOT is not provided."
    exit 1
fi


# GenomicSpanTokenizer（pre/post backbone 默认都来自 gene_express_bi_mamba）
python -m train \
    experiment=hg38/gene_express \
    wandb.mode=online \
    wandb.group="CAGE_${Cell_Type}_GenomicSpanTokenizer" \
    wandb.name=prebi_postbi_d128_span8163264 \
    hydra.run.dir="./outputs/gene_exp_CAGE_${Cell_Type}_GenomicSpanTokenizer/prebi_postbi_d128_span8163264" \
    train.single_CV=11 \
    dataset.expr_type=CAGE \
    dataset.cell_type="$Cell_Type" \
    model="genomic_span_tokenizer" \
    task="gene_pred" \
    model.d_model=128 \
    model.span_sizes=[8,16,32,64] \
    model.stride_ratio=0.5 \
    model.num_latent_tokens=16 \
    model.pre_token_backbone.config.n_layer=2 \
    model.post_token_backbone.config.n_layer=2 \
    dataset.data_folder="$DATA_ROOT"

