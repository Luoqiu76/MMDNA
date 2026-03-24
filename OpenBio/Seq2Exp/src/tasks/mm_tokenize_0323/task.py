from __future__ import annotations


class MMTokenize0323GenePredTask:
    def __init__(self, dataset=None, model=None, loss=None, loss_val=None, metrics=None, torchmetrics=None):
        from src.tasks.tasks import BaseTask  # local import to avoid circular import at module load

        self._base = BaseTask(
            dataset=dataset,
            model=model,
            loss=loss,
            loss_val=loss_val,
            metrics=metrics,
            torchmetrics=torchmetrics,
        )

    def __getattr__(self, item):
        return getattr(self._base, item)

    def forward(self, batch, encoder, model, decoder, _state):
        del encoder, decoder, _state
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        del eid
        pred_expr, aux_info, _ = model(
            seqs=seqs,
            signals=signals,
            mask_regions=mask_regions,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            rna_feat=rna_feat,
        )
        return pred_expr, y_expr, aux_info

