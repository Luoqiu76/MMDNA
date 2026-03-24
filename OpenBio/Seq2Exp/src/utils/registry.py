"""Class registry for models, layers, optimizers, and schedulers.

"""

optimizer = {
    "adam": "torch.optim.Adam",
    "adamw": "torch.optim.AdamW",
    "rmsprop": "torch.optim.RMSprop",
    "sgd": "torch.optim.SGD",
    "lamb": "src.utils.optim.lamb.JITLamb",
}

scheduler = {
    "constant": "transformers.get_constant_schedule",
    "plateau": "torch.optim.lr_scheduler.ReduceLROnPlateau",
    "step": "torch.optim.lr_scheduler.StepLR",
    "multistep": "torch.optim.lr_scheduler.MultiStepLR",
    "cosine": "torch.optim.lr_scheduler.CosineAnnealingLR",
    "constant_warmup": "transformers.get_constant_schedule_with_warmup",
    "linear_warmup": "transformers.get_linear_schedule_with_warmup",
    "cosine_warmup": "transformers.get_cosine_schedule_with_warmup",
    "cosine_warmup_timm": "src.utils.optim.schedulers.TimmCosineLRScheduler",
}

model = {
    "EPInformer": "src.models.sequence.EPInformer.EPInformer_v2",
    "GeneExpBiMamba": "src.models.sequence.GeneExpformer.GeneExpBiMamba",
    "GeneExpMamba": "src.models.sequence.GeneExpformer.GeneExpMamba",
    "GeneExpHyena": "src.models.sequence.GeneExpformer.GeneExpHyena",
    "BiMambaMIRNP": "src.models.sequence.GeneExpformer.GeneBiMambaMIRNP",
    "Enformer": "src.models.sequence.Enformer.GeneEnformer",
    "GenomicSpanTokenizer": "src.models.sequence.GenomicSpanTokenizer.GenomicSpanTokenizerModel",
    "GatedMultiKernelSpanModel": "src.models.sequence.GatedMultiKernelSpanModel.GatedMultiKernelSpanModel",
    "PeakWeightedSpanModel": "src.models.sequence.PeakWeightedSpanModel.PeakWeightedSpanModel",
    "DeformableSpanConvModel": "src.models.sequence.DeformableSpanConvModel.DeformableSpanConvModel",
    "DualStreamLateFuseModel": "src.models.sequence.DualStreamLateFuseModel.DualStreamLateFuseModel",
    "EpiGateModulationModel": "src.models.sequence.EpiGateModulationModel.EpiGateModulationModel",
    "ConflictAwareFuseModel": "src.models.sequence.ConflictAwareFuseModel.ConflictAwareFuseModel",
    "AdaptiveDepthRouterModel": "src.models.sequence.AdaptiveDepthRouterModel.AdaptiveDepthRouterModel",
    "PeakDensityAdaptiveScaleModel": "src.models.sequence.PeakDensityAdaptiveScaleModel.PeakDensityAdaptiveScaleModel",
    "RegionAwareCompressionModel": "src.models.sequence.RegionAwareCompressionModel.RegionAwareCompressionModel",
    "MaskPriorCompressionModel": "src.models.sequence.MaskPriorCompressionModel.MaskPriorCompressionModel",
    "RoleSplitLatentModel": "src.models.sequence.RoleSplitLatentModel.RoleSplitLatentModel",
    "ScaleMixtureAggregatorModel": "src.models.sequence.ScaleMixtureAggregatorModel.ScaleMixtureAggregatorModel",
    "CenterProtectedScaleMixtureModel": "src.models.sequence.CenterProtectedScaleMixtureModel.CenterProtectedScaleMixtureModel",
    "SignalConditionedScaleMixtureModel": "src.models.sequence.SignalConditionedScaleMixtureModel.SignalConditionedScaleMixtureModel",
    "DistalSignalPruningModel": "src.models.sequence.DistalSignalPruningModel.DistalSignalPruningModel",
    "PromoterDistalBudgetedModel": "src.models.sequence.PromoterDistalBudgetedModel.PromoterDistalBudgetedModel",
    "PromoterDistalBudgetedAnchorModel": "src.models.sequence.mm_tokenize_0323.family.PromoterDistalBudgetedAnchorModel",
    "SignalConditionedCosineBoundaryChunkerModel": "src.models.sequence.mm_tokenize_0323.family.SignalConditionedCosineBoundaryChunkerModel",
    "MultiModalToMeSoftMergerModel": "src.models.sequence.mm_tokenize_0323.family.MultiModalToMeSoftMergerModel",
    "SignalGatedMoEBoundaryRouterModel": "src.models.sequence.mm_tokenize_0323.family.SignalGatedMoEBoundaryRouterModel",
    "PromoterCenterProtectedDifferentiableSegmenterModel": "src.models.sequence.mm_tokenize_0323.family.PromoterCenterProtectedDifferentiableSegmenterModel",
    "PeakAwareAdaptiveMaskSegmentationModel": "src.models.sequence.mm_tokenize_0323.family.PeakAwareAdaptiveMaskSegmentationModel",
    "PeakAwareResidualFloorMaskSegmentationModel": "src.models.sequence.mm_tokenize_0323.peakaware_floor.PeakAwareResidualFloorMaskSegmentationModel",
    "PeakAwareResidualMaskSegmentationModel": "src.models.sequence.mm_tokenize_0323.peakaware_residual.PeakAwareResidualMaskSegmentationModel",
    "CrossAttnSignalBoundaryPredictorModel": "src.models.sequence.mm_tokenize_0323.family.CrossAttnSignalBoundaryPredictorModel",
    "DistalPruningSoftMergerModel": "src.models.sequence.mm_tokenize_0323.family.DistalPruningSoftMergerModel",
    "HierarchicalMultiResSignalChunkerModel": "src.models.sequence.mm_tokenize_0323.family.HierarchicalMultiResSignalChunkerModel",
    "VariateAwareSignalTokenizerModel": "src.models.sequence.mm_tokenize_0323.family.VariateAwareSignalTokenizerModel",
    "MotifConditionedSignalMergerModel": "src.models.sequence.mm_tokenize_0323.family.MotifConditionedSignalMergerModel",
    "SoftSegmentationHeadWithSignalReconstructionModel": "src.models.sequence.mm_tokenize_0323.family.SoftSegmentationHeadWithSignalReconstructionModel",
    "BudgetedSignalTokenAllocatorModel": "src.models.sequence.mm_tokenize_0323.family.BudgetedSignalTokenAllocatorModel",
    "GatedConvBoundaryNetModel": "src.models.sequence.mm_tokenize_0323.family.GatedConvBoundaryNetModel",
    "MambaBoundaryPredictorModel": "src.models.sequence.mm_tokenize_0323.family.MambaBoundaryPredictorModel",
    "EndToEndJointTrainingSegmenterModel": "src.models.sequence.mm_tokenize_0323.family.EndToEndJointTrainingSegmenterModel",
}

layer = {
    "hyena": "src.models.sequence.hyena.HyenaOperator",
    "hyena-filter": "src.models.sequence.hyena.HyenaFilter",
}

callbacks = {
    "learning_rate_monitor": "pytorch_lightning.callbacks.LearningRateMonitor",
    "model_checkpoint": "pytorch_lightning.callbacks.ModelCheckpoint",
    "model_checkpoint_every_n_steps": "pytorch_lightning.callbacks.ModelCheckpoint",
    "model_checkpoint_every_epoch": "pytorch_lightning.callbacks.ModelCheckpoint",
    "early_stopping": "pytorch_lightning.callbacks.EarlyStopping",
    "swa": "pytorch_lightning.callbacks.StochasticWeightAveraging",
    "rich_model_summary": "pytorch_lightning.callbacks.RichModelSummary",
    "rich_progress_bar": "pytorch_lightning.callbacks.RichProgressBar",
    "params": "src.callbacks.params.ParamsLog",
    "timer": "src.callbacks.timer.Timer",
    "val_every_n_global_steps": "src.callbacks.validation.ValEveryNGlobalSteps",
    "quick_loss_trend": "tools.quick_iter.loss_trend_callback.QuickLossTrendCallback",
}

model_state_hook = {
    'load_backbone': 'src.models.sequence.dna_embedding.load_backbone',
}
