from __future__ import annotations

import torch
import torch.nn.functional as F


def mm_tokenize_0323_composite_loss(
    inputs,
    target,
    signal_recon_loss=None,
    segmentation_loss=None,
    merge_recon_loss=None,
    boundary_entropy_loss=None,
    signal_recon_weight=0.10,
    segmentation_weight=0.10,
    merge_recon_weight=0.05,
    boundary_entropy_weight=0.01,
    **kwargs,
):
    del kwargs
    loss_dict = {"pred_loss": F.smooth_l1_loss(inputs, target)}

    zero = torch.zeros((), device=inputs.device, dtype=inputs.dtype)
    signal_recon_loss = zero if signal_recon_loss is None else signal_recon_loss
    segmentation_loss = zero if segmentation_loss is None else segmentation_loss
    merge_recon_loss = zero if merge_recon_loss is None else merge_recon_loss
    boundary_entropy_loss = zero if boundary_entropy_loss is None else boundary_entropy_loss

    if float(signal_recon_weight) != 0.0:
        loss_dict["signal_recon_loss"] = float(signal_recon_weight) * signal_recon_loss
    if float(segmentation_weight) != 0.0:
        loss_dict["segmentation_loss"] = float(segmentation_weight) * segmentation_loss
    if float(merge_recon_weight) != 0.0:
        loss_dict["merge_recon_loss"] = float(merge_recon_weight) * merge_recon_loss
    if float(boundary_entropy_weight) != 0.0:
        loss_dict["boundary_entropy_loss"] = float(boundary_entropy_weight) * boundary_entropy_loss
    return loss_dict

