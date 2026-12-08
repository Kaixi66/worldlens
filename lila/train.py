from utils.worldlens_health import WorldLensHealthMonitor
import os
import sys
import json
import random
import torch
import numpy as np
import logging
import argparse
import math
import time
from collections import Counter
from datetime import datetime
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from dataloader.dataset import (
    WorldLensBatchScaleBatchSampler, collate_fn, create_dataset)
from utils.train_utils import count_parameters
from models.model_runner import ModelFactory, VLAWrapper


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return OmegaConf.load(config_path)


class LossLogger:
    METRICS = (
        ("Loss_Flow", "loss_mse", ".6f"),
        ("Loss_Future", "loss_future_feat", ".6f"),
        ("Loss_WorldLens", "loss_worldlens", ".6f"),
        ("Lambda_WorldLens", "lambda_worldlens", ".6f"),
        ("Lambda_WorldLens_Ratio", "lambda_worldlens_ratio", ".6f"),
        ("WorldLens_Weight_Phase", "worldlens_weight_phase", "d"),
        ("Loss_Base", "loss_base", ".6f"),
        ("Weighted_WorldLens", "weighted_worldlens", ".6f"),
        ("WorldLens_Base_Ratio", "worldlens_base_ratio", ".6f"),
        ("Pos_Sim", "pos_sim", ".6f"),
        ("Negative_Sim", "negative_sim", ".6f"),
        ("Retrieval_Acc", "retrieval_acc", ".6f"),
        ("Candidate_Acc", "candidate_acc", ".6f"),
        ("State_Endpoint_Error", "state_endpoint_error", ".8f"),
        ("Loss_Flow_Pos_0_7", "loss_flow_pos_0_7", ".6f"),
        ("Loss_Flow_Pos_8_15", "loss_flow_pos_8_15", ".6f"),
        ("Loss_Flow_Pos_16_31", "loss_flow_pos_16_31", ".6f"),
        ("Loss_Flow_Executed", "loss_flow_executed", ".6f"),
        ("Final_Hidden_Norm", "final_hidden_norm", ".6f"),
        ("Final_Hidden_Std", "final_hidden_std", ".6f"),
        ("World_Residual_Norm", "world_residual_norm", ".6f"),
        ("World_Residual_Std", "world_residual_std", ".6f"),
        ("Action_Residual_Norm", "action_residual_norm", ".6f"),
        ("Action_Residual_Std", "action_residual_std", ".6f"),
        ("Action_LogSig_L1_Raw_Norm", "action_logsig_l1_raw_norm", ".6f"),
        ("Action_LogSig_L2_Raw_Norm", "action_logsig_l2_raw_norm", ".6f"),
        ("Action_LogSig_L2_L1_Ratio", "action_logsig_l2_l1_ratio", ".6f"),
        ("World_LogSig_L1_Raw_Norm", "world_logsig_l1_raw_norm", ".6f"),
        ("World_LogSig_L2_Raw_Norm", "world_logsig_l2_raw_norm", ".6f"),
        ("World_LogSig_L2_L1_Ratio", "world_logsig_l2_l1_ratio", ".6f"),
        ("Action_LogSig_L1_Calibrated_Norm", "action_logsig_l1_calibrated_norm", ".6f"),
        ("Action_LogSig_L2_Calibrated_Norm", "action_logsig_l2_calibrated_norm", ".6f"),
        ("Action_LogSig_L2_Energy_Fraction", "action_logsig_l2_energy_fraction", ".6f"),
        ("World_LogSig_L1_Calibrated_Norm", "world_logsig_l1_calibrated_norm", ".6f"),
        ("World_LogSig_L2_Calibrated_Norm", "world_logsig_l2_calibrated_norm", ".6f"),
        ("World_LogSig_L2_Energy_Fraction", "world_logsig_l2_energy_fraction", ".6f"),
        ("Loss_S1", "loss_s1", ".6f"),
        ("Loss_S2", "loss_s2", ".6f"),
        ("Loss_S4", "loss_s4", ".6f"),
        ("Loss_S8", "loss_s8", ".6f"),
        ("Loss_S16", "loss_s16", ".6f"),
        ("Pos_Sim_S1", "pos_sim_s1", ".6f"),
        ("Pos_Sim_S2", "pos_sim_s2", ".6f"),
        ("Pos_Sim_S4", "pos_sim_s4", ".6f"),
        ("Pos_Sim_S8", "pos_sim_s8", ".6f"),
        ("Pos_Sim_S16", "pos_sim_s16", ".6f"),
        ("Candidate_Acc_S1", "candidate_acc_s1", ".6f"),
        ("Candidate_Acc_S2", "candidate_acc_s2", ".6f"),
        ("Candidate_Acc_S4", "candidate_acc_s4", ".6f"),
        ("Candidate_Acc_S8", "candidate_acc_s8", ".6f"),
        ("Candidate_Acc_S16", "candidate_acc_s16", ".6f"),
        ("WorldLens_Samples", "worldlens_sample_count", "d"),
        ("Positive_Probability", "positive_probability", ".6f"),
        ("Same_Episode_Probability", "same_episode_probability", ".6f"),
        ("Cross_Episode_Probability", "cross_episode_probability", ".6f"),
        ("Same_Episode_Prob_Per_Candidate", "same_episode_probability_per_candidate", ".6f"),
        ("Cross_Episode_Prob_Per_Candidate", "cross_episode_probability_per_candidate", ".6f"),
        ("Same_Episode_Mass_Fraction", "same_episode_mass_fraction", ".6f"),
        ("Same_Episode_Mass_Uniform", "same_episode_mass_uniform", ".6f"),
        ("Hardest_Is_Same_Episode", "hardest_is_same_episode", ".6f"),
        ("Same_Episode_Acc", "same_episode_acc", ".6f"),
        ("Cross_Episode_Acc", "cross_episode_acc", ".6f"),
        ("Same_Episode_Margin", "same_episode_margin", ".6f"),
        ("Cross_Episode_Margin", "cross_episode_margin", ".6f"),
        ("Same_Episode_Distance_Over_L", "same_episode_distance_over_l", ".6f"),
        ("Same_Episode_Distance_Over_L_Min", "same_episode_distance_over_l_min", ".6f"),
        ("Same_Task_Cross_Fraction", "same_task_cross_fraction", ".6f"),
        ("Same_Task_Cross_Acc", "same_task_cross_acc", ".6f"),
        ("Cross_Task_Cross_Acc", "cross_task_cross_acc", ".6f"),
        ("Same_Task_Cross_Prob_Per_Candidate", "same_task_cross_probability_per_candidate", ".6f"),
        ("Cross_Task_Cross_Prob_Per_Candidate", "cross_task_cross_probability_per_candidate", ".6f"),
        ("EB_World_Path_Count", "episode_balanced_world_path_count", ".6f"),
        ("Same_Episode_Acc_Near", "same_episode_acc_near", ".6f"),
        ("Same_Episode_Acc_Mid", "same_episode_acc_mid", ".6f"),
        ("Same_Episode_Acc_Far", "same_episode_acc_far", ".6f"),
        ("Same_Episode_Band_Fraction_Near", "same_episode_band_fraction_near", ".6f"),
        ("Same_Episode_Band_Fraction_Mid", "same_episode_band_fraction_mid", ".6f"),
        ("Same_Episode_Band_Fraction_Far", "same_episode_band_fraction_far", ".6f"),
        ("Same_Episode_Mass_Fraction_S1", "same_episode_mass_fraction_s1", ".6f"),
        ("Hardest_Is_Same_Episode_S1", "hardest_is_same_episode_s1", ".6f"),
        ("Same_Episode_Acc_S1", "same_episode_acc_s1", ".6f"),
        ("Cross_Episode_Acc_S1", "cross_episode_acc_s1", ".6f"),
        ("Same_Episode_Mass_Fraction_S2", "same_episode_mass_fraction_s2", ".6f"),
        ("Hardest_Is_Same_Episode_S2", "hardest_is_same_episode_s2", ".6f"),
        ("Same_Episode_Acc_S2", "same_episode_acc_s2", ".6f"),
        ("Cross_Episode_Acc_S2", "cross_episode_acc_s2", ".6f"),
        ("Same_Episode_Mass_Fraction_S4", "same_episode_mass_fraction_s4", ".6f"),
        ("Hardest_Is_Same_Episode_S4", "hardest_is_same_episode_s4", ".6f"),
        ("Same_Episode_Acc_S4", "same_episode_acc_s4", ".6f"),
        ("Cross_Episode_Acc_S4", "cross_episode_acc_s4", ".6f"),
        ("Same_Episode_Mass_Fraction_S8", "same_episode_mass_fraction_s8", ".6f"),
        ("Hardest_Is_Same_Episode_S8", "hardest_is_same_episode_s8", ".6f"),
        ("Same_Episode_Acc_S8", "same_episode_acc_s8", ".6f"),
        ("Cross_Episode_Acc_S8", "cross_episode_acc_s8", ".6f"),
        ("Same_Episode_Mass_Fraction_S16", "same_episode_mass_fraction_s16", ".6f"),
        ("Hardest_Is_Same_Episode_S16", "hardest_is_same_episode_s16", ".6f"),
        ("Same_Episode_Acc_S16", "same_episode_acc_s16", ".6f"),
        ("Cross_Episode_Acc_S16", "cross_episode_acc_s16", ".6f"),
        ("WorldLens_Scored_Anchors", "worldlens_scored_anchor_count", "d"),
        ("WorldLens_No_Negative_Anchors", "worldlens_no_negative_anchor_count", "d"),
        ("WorldLens_No_Same_Episode", "worldlens_no_same_episode_count", "d"),
        ("WorldLens_No_Cross_Episode", "worldlens_no_cross_episode_count", "d"),
        ("Same_Episode_Negative_Count", "same_episode_negative_count", ".6f"),
        ("Cross_Episode_Negative_Count", "cross_episode_negative_count", ".6f"),
        ("Same_Episode_Negative_Min", "same_episode_negative_min", "d"),
        ("Same_Episode_Negative_Max", "same_episode_negative_max", "d"),
        ("Cross_Episode_Negative_Min", "cross_episode_negative_min", "d"),
        ("Cross_Episode_Negative_Max", "cross_episode_negative_max", "d"),
        ("Negative_Candidate_Count", "negative_candidate_count", ".6f"),
        ("Negative_Candidate_Availability", "negative_candidate_availability", ".6f"),
        ("WorldLens_Position_Mean", "worldlens_position_mean", ".4f"),
        ("WorldLens_Position_Min", "worldlens_position_min", ".0f"),
        ("WorldLens_Position_Max", "worldlens_position_max", ".0f"),
        ("WorldLens_Executed_Path_Ratio", "worldlens_executed_path_ratio", ".6f"),
        ("Loss_WorldLens_Executed", "loss_worldlens_executed", ".6f"),
        ("Loss_WorldLens_Tail", "loss_worldlens_tail", ".6f"),
        ("Candidate_Acc_Executed", "candidate_acc_executed", ".6f"),
        ("Candidate_Acc_Tail", "candidate_acc_tail", ".6f"),
        ("Scale_Mean", "worldlens_scale_mean", ".4f"),
        ("Scale_Min", "worldlens_scale_min", ".0f"),
        ("Scale_Max", "worldlens_scale_max", ".0f"),
        ("Scale_1_Count", "worldlens_scale_1_count", "d"),
        ("Scale_2_Count", "worldlens_scale_2_count", "d"),
        ("Scale_4_Count", "worldlens_scale_4_count", "d"),
        ("Scale_8_Count", "worldlens_scale_8_count", "d"),
        ("Scale_16_Count", "worldlens_scale_16_count", "d"),
        ("LR", "learning_rate", ".8e"),
        ("QFormer_LR", "qformer_learning_rate", ".8e"),
        ("Grad_Norm", "grad_norm", ".6f"),
        ("Grad_Norm_WorldLens_Branch", "worldlens_branch_grad_norm", ".6f"),
        ("QFormer_Grad_Norm", "qformer_grad_norm", ".6f"),
        ("Action_Projector_Grad_Norm", "action_projector_grad_norm", ".6f"),
        ("QFormer_ActionProjector_Grad_Ratio", "qformer_action_projector_grad_ratio", ".6f"),
        ("QFormer_Param_Norm", "qformer_param_norm", ".6f"),
        ("QFormer_Update_Norm", "qformer_update_norm", ".6f"),
        ("QFormer_Update_Ratio", "qformer_update_ratio", ".8e"),
        ("QFormer_Changed_Element_Fraction", "qformer_changed_element_fraction", ".6f"),
        ("Action_Projector_Param_Norm", "action_projector_param_norm", ".6f"),
        ("Action_Projector_Update_Norm", "action_projector_update_norm", ".6f"),
        ("Action_Projector_Update_Ratio", "action_projector_update_ratio", ".8e"),
        ("Action_Projector_Changed_Element_Fraction", "action_projector_changed_element_fraction", ".6f"),
        ("QFormer_ActionProjector_Update_Ratio", "qformer_action_projector_update_ratio", ".6f"),
        ("Grad_Cos_Shared", "grad_cos_shared", ".6f"),
        ("Grad_Norm_Base_Shared", "grad_norm_base_shared", ".6f"),
        ("Grad_Norm_WorldLens_Shared", "grad_norm_worldlens_shared", ".6f"),
        ("Weighted_Grad_Ratio", "weighted_grad_ratio", ".6f"),
        ("Grad_Cos_Input", "grad_cos_input", ".6f"),
        ("Grad_Cos_B1_4", "grad_cos_b1_4", ".6f"),
        ("Grad_Cos_B5_8", "grad_cos_b5_8", ".6f"),
        ("Grad_Cos_B9_10", "grad_cos_b9_10", ".6f"),
        ("Grad_Cos_B11_12", "grad_cos_b11_12", ".6f"),
        ("Grad_Norm_Base_Input", "grad_norm_base_input", ".6f"),
        ("Grad_Norm_Base_B1_4", "grad_norm_base_b1_4", ".6f"),
        ("Grad_Norm_Base_B5_8", "grad_norm_base_b5_8", ".6f"),
        ("Grad_Norm_Base_B9_10", "grad_norm_base_b9_10", ".6f"),
        ("Grad_Norm_Base_B11_12", "grad_norm_base_b11_12", ".6f"),
        ("Grad_Norm_WorldLens_Input", "grad_norm_worldlens_input", ".6f"),
        ("Grad_Norm_WorldLens_B1_4", "grad_norm_worldlens_b1_4", ".6f"),
        ("Grad_Norm_WorldLens_B5_8", "grad_norm_worldlens_b5_8", ".6f"),
        ("Grad_Norm_WorldLens_B9_10", "grad_norm_worldlens_b9_10", ".6f"),
        ("Grad_Norm_WorldLens_B11_12", "grad_norm_worldlens_b11_12", ".6f"),
        ("Weighted_Grad_Ratio_Input", "weighted_grad_ratio_input", ".6f"),
        ("Weighted_Grad_Ratio_B1_4", "weighted_grad_ratio_b1_4", ".6f"),
        ("Weighted_Grad_Ratio_B5_8", "weighted_grad_ratio_b5_8", ".6f"),
        ("Weighted_Grad_Ratio_B9_10", "weighted_grad_ratio_b9_10", ".6f"),
        ("Weighted_Grad_Ratio_B11_12", "weighted_grad_ratio_b11_12", ".6f"),
        ("Update_Time_s", "update_time_s", ".4f"),
        ("Data_Time_s", "data_time_s", ".4f"),
        ("GPU_Peak_Allocated_GB", "gpu_peak_allocated_gb", ".4f"),
        ("GPU_Peak_Reserved_GB", "gpu_peak_reserved_gb", ".4f"),
    )

    # Keys that are absent on steps without WorldLens anchors / grad diagnostics log NaN, not 0.
    NAN_DEFAULT_KEYS = {
        "action_projector_changed_element_fraction", "action_projector_grad_norm", "action_projector_param_norm",
        "action_projector_update_norm", "action_projector_update_ratio", "candidate_acc",
        "candidate_acc_executed", "candidate_acc_s1", "candidate_acc_s16",
        "candidate_acc_s2", "candidate_acc_s4", "candidate_acc_s8",
        "candidate_acc_tail", "cross_episode_acc", "cross_episode_acc_s1",
        "cross_episode_acc_s16", "cross_episode_acc_s2", "cross_episode_acc_s4",
        "cross_episode_acc_s8", "cross_episode_margin", "cross_episode_probability",
        "cross_episode_probability_per_candidate", "cross_task_cross_acc", "cross_task_cross_probability_per_candidate",
        "episode_balanced_world_path_count", "grad_cos_b11_12", "grad_cos_b1_4",
        "grad_cos_b5_8", "grad_cos_b9_10", "grad_cos_input",
        "grad_cos_shared", "grad_norm_base_b11_12", "grad_norm_base_b1_4",
        "grad_norm_base_b5_8", "grad_norm_base_b9_10", "grad_norm_base_input",
        "grad_norm_base_shared", "grad_norm_worldlens_b11_12", "grad_norm_worldlens_b1_4",
        "grad_norm_worldlens_b5_8", "grad_norm_worldlens_b9_10", "grad_norm_worldlens_input",
        "grad_norm_worldlens_shared", "hardest_is_same_episode", "hardest_is_same_episode_s1",
        "hardest_is_same_episode_s16", "hardest_is_same_episode_s2", "hardest_is_same_episode_s4",
        "hardest_is_same_episode_s8", "loss_worldlens_executed", "loss_worldlens_tail",
        "negative_candidate_count", "positive_probability", "qformer_action_projector_grad_ratio",
        "qformer_action_projector_update_ratio", "qformer_changed_element_fraction", "qformer_grad_norm",
        "qformer_param_norm", "qformer_update_norm", "qformer_update_ratio",
        "same_episode_acc", "same_episode_acc_far", "same_episode_acc_mid",
        "same_episode_acc_near", "same_episode_acc_s1", "same_episode_acc_s16",
        "same_episode_acc_s2", "same_episode_acc_s4", "same_episode_acc_s8",
        "same_episode_band_fraction_far", "same_episode_band_fraction_mid", "same_episode_band_fraction_near",
        "same_episode_distance_over_l", "same_episode_distance_over_l_min", "same_episode_margin",
        "same_episode_mass_fraction", "same_episode_mass_fraction_s1", "same_episode_mass_fraction_s16",
        "same_episode_mass_fraction_s2", "same_episode_mass_fraction_s4", "same_episode_mass_fraction_s8",
        "same_episode_mass_uniform", "same_episode_probability", "same_episode_probability_per_candidate",
        "same_task_cross_acc", "same_task_cross_fraction", "same_task_cross_probability_per_candidate",
        "state_endpoint_error", "weighted_grad_ratio", "weighted_grad_ratio_b11_12",
        "weighted_grad_ratio_b1_4", "weighted_grad_ratio_b5_8", "weighted_grad_ratio_b9_10",
        "weighted_grad_ratio_input",
    }

    def __init__(self, log_dir="log/loss"):
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file = os.path.join(log_dir, f"train_loss_{timestamp}.csv")
        with open(self.log_file, 'w') as f:
            headers = ["Epoch", "Step", "Global_Step", "Loss"]
            headers.extend(header for header, _, _ in self.METRICS)
            f.write(",".join(headers) + "\n")

    def log(self, epoch, step, global_step, loss, info):
        values = [str(epoch), str(step), str(global_step), f"{loss:.6f}"]
        for _, key, format_spec in self.METRICS:
            default = float("nan") if key in self.NAN_DEFAULT_KEYS else 0
            value = info.get(key, default)
            values.append(format(int(value), format_spec) if format_spec == "d"
                          else format(float(value), format_spec))
        with open(self.log_file, 'a') as f:
            f.write(",".join(values) + "\n")


def build_train_config_from_yaml(cfg):
    """Extract the training-parameter dict needed by VLAWrapper from OmegaConf cfg.training"""
    t = cfg.training
    ff = cfg.model.get('future_feat', {})
    worldlens = cfg.model.get('worldlens', {})
    return {
        'time_mu': t.time_mu,
        'time_sigma': t.time_sigma,
        'use_vel_weight': t.use_vel_weight,
        'vel_weight_alpha': t.vel_weight_alpha,
        'vel_weight_sigma': t.vel_weight_sigma,
        'use_future_feat': ff.get('enabled', False) if ff else False,
        'lambda_future_feat': t.get('lambda_future_feat', 0.0),
        'use_worldlens': worldlens.get('enabled', False) if worldlens else False,
        'lambda_worldlens': t.get('lambda_worldlens', 0.0),
        'worldlens_temperature': t.get('worldlens_temperature', 0.07),
        'action_execution_horizon': cfg.common.get('action_execution_horizon', 16),
    }


def parameter_grad_norm(parameters):
    """L2 norm over existing parameter gradients, computed before clipping."""
    squared_norms = [
        parameter.grad.detach().float().norm(2).square()
        for parameter in parameters if parameter.grad is not None
    ]
    if not squared_norms:
        return 0.0
    return torch.stack(squared_norms).sum().sqrt().item()


def snapshot_parameters(parameters):
    """Take a detached snapshot only at sparse optimizer diagnostics steps."""
    return [parameter.detach().clone() for parameter in parameters]


def parameter_update_diagnostics(parameters, before, eps=1e-12):
    """Measure the exact AdamW parameter displacement relative to parameter norm."""
    parameters = list(parameters)
    if len(parameters) != len(before):
        raise ValueError("Parameter snapshot length changed across optimizer.step()")
    if not parameters:
        return {
            "param_norm": float("nan"),
            "update_norm": float("nan"),
            "update_ratio": float("nan"),
            "changed_element_fraction": float("nan"),
        }
    param_squared = None
    update_squared = None
    changed_elements = 0
    total_elements = 0
    for parameter, old_parameter in zip(parameters, before):
        old_float = old_parameter.float()
        parameter_float = parameter.detach().float()
        current_param_squared = old_float.square().sum()
        current_update_squared = (parameter_float - old_float).square().sum()
        changed_elements += int(torch.count_nonzero(
            parameter.detach() != old_parameter).item())
        total_elements += parameter.numel()
        param_squared = (current_param_squared if param_squared is None
                         else param_squared + current_param_squared)
        update_squared = (current_update_squared if update_squared is None
                          else update_squared + current_update_squared)
    param_norm = param_squared.sqrt()
    update_norm = update_squared.sqrt()
    return {
        "param_norm": param_norm.item(),
        "update_norm": update_norm.item(),
        "update_ratio": (
            (update_norm / param_norm).item()
            if param_norm > eps else float("nan")),
        "changed_element_fraction": changed_elements / total_elements,
    }


def build_optimizer_and_scheduler(model, lr, lr_min, betas, weight_decay,
                                  total_steps, qformer_lr_scale=1.0):
    """Build AdamW while keeping the Q-Former LR scale over the full cosine.

    ``CosineAnnealingLR`` has one absolute ``eta_min`` for every parameter
    group. With a scaled Q-Former initial LR that would silently erase the
    scale late in training. A common multiplicative cosine factor preserves
    both the initial and final LR ratios.
    """
    if qformer_lr_scale <= 0.0:
        raise ValueError(
            f"worldlens_qformer_lr_scale must be positive, got {qformer_lr_scale}")
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")

    named_parameters = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    qformer_parameters = [
        parameter for name, parameter in named_parameters
        if name.startswith("worldlens_world_encoder.")
    ]
    use_scaled_group = bool(qformer_parameters) and not math.isclose(
        qformer_lr_scale, 1.0, rel_tol=0.0, abs_tol=1e-12)
    if use_scaled_group:
        qformer_ids = {id(parameter) for parameter in qformer_parameters}
        main_parameters = [
            parameter for _, parameter in named_parameters
            if id(parameter) not in qformer_ids
        ]
        optimizer = AdamW(
            [
                {"params": main_parameters, "lr": lr},
                {"params": qformer_parameters, "lr": lr * qformer_lr_scale},
            ],
            lr=lr,
            betas=tuple(betas),
            weight_decay=weight_decay,
        )
        final_factor = lr_min / lr

        def cosine_factor(step):
            progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
            return final_factor + (1.0 - final_factor) * (
                1.0 + math.cos(math.pi * progress)) * 0.5

        scheduler = LambdaLR(
            optimizer, lr_lambda=[cosine_factor, cosine_factor])
        qformer_group_index = 1
    else:
        optimizer = AdamW(
            [parameter for _, parameter in named_parameters],
            lr=lr,
            betas=tuple(betas),
            weight_decay=weight_decay,
        )
        scheduler = CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=lr_min)
        qformer_group_index = 0
    return optimizer, scheduler, qformer_parameters, qformer_group_index


def should_run_worldlens_grad_diagnostics(next_global_step, is_update_boundary,
                                     interval):
    return (is_update_boundary and interval > 0
            and next_global_step % interval == 0)


def compute_worldlens_weight(next_global_step, peak_weight, warmup_steps):
    """Return the resume-safe WorldLens weight and its phase (0=warmup, 1=constant).

    Uses optimizer-step indices, so restoring global_step restores the schedule.
    """
    if next_global_step <= 0:
        raise ValueError(
            f"next_global_step must be positive, got {next_global_step}")
    if peak_weight < 0.0:
        raise ValueError(f"peak_weight must be non-negative, got {peak_weight}")
    if warmup_steps > 0 and next_global_step <= warmup_steps:
        return peak_weight * float(next_global_step) / float(warmup_steps), 0
    return peak_weight, 1


def build_worldlens_gradient_parameter_groups(model):
    """Select fixed architectural bands for localized conflict diagnostics."""
    named_parameters = list(model.named_parameters())

    def matching(prefixes):
        return [parameter for name, parameter in named_parameters
                if parameter.requires_grad and name.startswith(prefixes)]

    return {
        "input": matching((
            "time_mlp.", "action_proj.", "proprio_proj.",
            "dino_adapters.", "concat_fusion.", "task_cond_proj.",
            "type_emb_", "register_tokens")),
        "b1_4": matching(tuple(f"blocks.{index}." for index in range(0, 4))),
        "b5_8": matching(tuple(f"blocks.{index}." for index in range(4, 8))),
        "b9_10": matching(tuple(f"blocks.{index}." for index in range(8, 10))),
        "b11_12": matching(tuple(f"blocks.{index}." for index in range(10, 12))),
    }


def compute_shared_gradient_diagnostics(loss_base, loss_worldlens, parameters,
                                        worldlens_weight, eps=1e-12,
                                        parameter_groups=None):
    """Compare base/WorldLens gradients with one pair of autograd.grad calls.

    The global result keeps the original shared-parameter definition. Optional
    groups reuse those same gradient tensors, so localized diagnostics add no
    backward traversals.
    """
    nan_result = {
        "grad_cos_shared": float("nan"),
        "grad_norm_base_shared": float("nan"),
        "grad_norm_worldlens_shared": float("nan"),
        "weighted_grad_ratio": float("nan"),
    }
    if (loss_base is None or loss_worldlens is None
            or not loss_base.requires_grad or not loss_worldlens.requires_grad):
        return nan_result

    parameters = [parameter for parameter in parameters if parameter.requires_grad]
    base_grads = torch.autograd.grad(
        loss_base, parameters, retain_graph=True, allow_unused=True)
    worldlens_grads = torch.autograd.grad(
        loss_worldlens, parameters, retain_graph=True, allow_unused=True)

    dot = None
    base_squared = None
    worldlens_squared = None
    for base_grad, worldlens_grad in zip(base_grads, worldlens_grads):
        if base_grad is None or worldlens_grad is None:
            continue
        base_float = base_grad.detach().float()
        worldlens_float = worldlens_grad.detach().float()
        current_dot = (base_float * worldlens_float).sum()
        current_base_squared = base_float.square().sum()
        current_worldlens_squared = worldlens_float.square().sum()
        dot = current_dot if dot is None else dot + current_dot
        base_squared = (current_base_squared if base_squared is None
                        else base_squared + current_base_squared)
        worldlens_squared = (current_worldlens_squared if worldlens_squared is None
                        else worldlens_squared + current_worldlens_squared)

    if dot is None:
        result = dict(nan_result)
    else:
        base_norm = base_squared.sqrt()
        worldlens_norm = worldlens_squared.sqrt()
        denominator = base_norm * worldlens_norm
        grad_cos = (dot / denominator).item() if denominator > eps else float("nan")
        weighted_ratio = (
            abs(float(worldlens_weight)) * worldlens_norm / base_norm).item() \
            if base_norm > eps else float("nan")
        result = {
            "grad_cos_shared": grad_cos,
            "grad_norm_base_shared": base_norm.item(),
            "grad_norm_worldlens_shared": worldlens_norm.item(),
            "weighted_grad_ratio": weighted_ratio,
        }

    if not parameter_groups:
        return result

    parameter_to_index = {id(parameter): index
                          for index, parameter in enumerate(parameters)}
    for group_name, group_parameters in parameter_groups.items():
        indices = [parameter_to_index[id(parameter)] for parameter in group_parameters
                   if id(parameter) in parameter_to_index]
        group_base_squared = None
        group_worldlens_squared = None
        group_dot = None
        for index in indices:
            base_grad, worldlens_grad = base_grads[index], worldlens_grads[index]
            if base_grad is not None:
                value = base_grad.detach().float().square().sum()
                group_base_squared = value if group_base_squared is None else group_base_squared + value
            if worldlens_grad is not None:
                value = worldlens_grad.detach().float().square().sum()
                group_worldlens_squared = value if group_worldlens_squared is None else group_worldlens_squared + value
            if base_grad is not None and worldlens_grad is not None:
                value = (base_grad.detach().float() * worldlens_grad.detach().float()).sum()
                group_dot = value if group_dot is None else group_dot + value

        base_norm = (group_base_squared.sqrt() if group_base_squared is not None
                     else loss_base.new_tensor(0.0))
        worldlens_norm = (group_worldlens_squared.sqrt() if group_worldlens_squared is not None
                     else loss_base.new_tensor(0.0))
        denominator = base_norm * worldlens_norm
        result[f"grad_cos_{group_name}"] = (
            (group_dot / denominator).item()
            if group_dot is not None and denominator > eps else float("nan"))
        result[f"grad_norm_base_{group_name}"] = base_norm.item()
        result[f"grad_norm_worldlens_{group_name}"] = worldlens_norm.item()
        result[f"weighted_grad_ratio_{group_name}"] = (
            (abs(float(worldlens_weight)) * worldlens_norm / base_norm).item()
            if base_norm > eps else float("nan"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VLA Training Script (DINOv3) - two-stage LR version")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--norm_stats_path", type=str, required=True,
                        help="LiLa normalization stats (written by utils/build_robotwin_subset.py)")
    parser.add_argument("--save_dir", type=str, default="./checkpoints_vla",
                        help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from after an interruption "
                             "(restores model + optimizer + scheduler + epoch, continues the "
                             "lr schedule saved in the checkpoint)")
    parser.add_argument("--init_from", type=str,
                        default=None,
                        help="Path to checkpoint to initialize model weights from "
                             "Only model weights "
                             "are loaded; optimizer and lr scheduler start fresh from --config. "
                             "Mutually exclusive with --resume.")
    parser.add_argument(
        "--set", dest="overrides", nargs="*", default=[], metavar="KEY=VALUE",
        help="OmegaConf dot-list overrides, e.g. --set training.batch_size=8 training.epochs=1",
    )
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Optional optimizer-step limit, useful for smoke tests")
    parser.add_argument("--no_save", action="store_true",
                        help="Do not write checkpoints (useful for smoke tests)")
    args = parser.parse_args()

    if args.resume and args.init_from:
        raise ValueError("--resume and --init_from are mutually exclusive: "
                         "--resume continues an interrupted run (inherits its lr schedule), "
                         "--init_from starts a new stage with a fresh lr schedule.")

    # =========================================================================
    # 1. Environment / Config
    # =========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    logger.info(f"Using device: {device}, Precision: {dtype}")

    config = load_config(args.config)
    if args.overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.overrides))

    # Training hyperparameters
    seed = int(config.training.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    epochs = config.training.epochs
    grad_accum_steps = config.training.grad_accum_steps
    save_interval_epoch = config.training.save_interval_epoch
    checkpoint_tag = str(config.training.get('checkpoint_tag', '')).strip()
    batch_size = config.training.batch_size
    grad_clip_norm = config.training.grad_clip_norm
    lr = config.training.learning_rate
    lr_min = config.training.lr_min

    if lr_min > lr:
        logger.warning(f"lr_min ({lr_min}) > learning_rate ({lr}): "
                       f"CosineAnnealingLR will RAISE the lr towards lr_min instead of decaying. "
                       f"Check your config.")

    logger.info(f"Seed: {seed}")
    logger.info(f"Epochs: {epochs} | Batch: {batch_size} | "
                f"grad_accum: {grad_accum_steps} | save_every: {save_interval_epoch} ep")
    logger.info(f"LR schedule: CosineAnnealingLR {lr:.2e} -> {lr_min:.2e}")
    logger.info(f"DINOv3 feat_layers: {list(config.model.vision_encoder.feat_layers)} | "
                f"include_cls_register: {config.model.vision_encoder.include_cls_register}")
    logger.info(f"Vel-Weight: {'ENABLED' if config.training.use_vel_weight else 'DISABLED'}")
    worldlens_cfg = config.model.get('worldlens', {})
    use_worldlens = bool(worldlens_cfg.get('enabled', False)) if worldlens_cfg else False
    lambda_worldlens_max = float(config.training.get('lambda_worldlens', 0.0))
    worldlens_warmup_ratio = float(config.training.get('worldlens_warmup_ratio', 0.0))
    worldlens_grad_diagnostics_interval = int(
        config.training.get('worldlens_grad_diagnostics_interval', 0))
    worldlens_qformer_lr_scale = float(
        config.training.get('worldlens_qformer_lr_scale', 1.0))
    if not 0.0 <= worldlens_warmup_ratio <= 1.0:
        raise ValueError(f"worldlens_warmup_ratio must be in [0,1], got {worldlens_warmup_ratio}")
    if worldlens_grad_diagnostics_interval < 0:
        raise ValueError(
            "worldlens_grad_diagnostics_interval must be non-negative, got "
            f"{worldlens_grad_diagnostics_interval}")
    if worldlens_qformer_lr_scale <= 0.0:
        raise ValueError(
            "worldlens_qformer_lr_scale must be positive, got "
            f"{worldlens_qformer_lr_scale}")
    if use_worldlens:
        logger.info(
            f"WorldLens: lambda={lambda_worldlens_max}, warmup_ratio={worldlens_warmup_ratio}, "
            f"temperature={config.training.worldlens_temperature}, "
            f"scales={list(config.training.worldlens_scales)}, "
            f"sample_ratio={config.training.worldlens_sample_ratio}, "
            f"same_episode_negatives={config.training.worldlens_num_same_episode_negatives}, "
            f"cross_episode_negatives={config.training.worldlens_num_cross_episode_negatives}, "
            f"exclusion={config.training.worldlens_negative_exclusion_multiplier}L, "
            f"qformer_lr_scale={worldlens_qformer_lr_scale}, "
            f"grad_diagnostics_every={worldlens_grad_diagnostics_interval} steps")

    # =========================================================================
    # 2. Dataset / DataLoader
    # =========================================================================
    train_dataset = create_dataset(config, val=False)

    data_generator = torch.Generator()
    data_generator.manual_seed(seed)
    worldlens_batch_sampler = None
    if use_worldlens:
        # One WorldLens scale per batch, drawn in the main process.
        worldlens_batch_sampler = WorldLensBatchScaleBatchSampler(
            len(train_dataset), batch_size,
            tuple(config.training.worldlens_scales), seed=seed, drop_last=True)
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=worldlens_batch_sampler,
            num_workers=config.system.num_workers,
            pin_memory=config.system.pin_memory,
            collate_fn=collate_fn,
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.system.num_workers,
            pin_memory=config.system.pin_memory,
            collate_fn=collate_fn,
            drop_last=True,
            generator=data_generator,
        )
    logger.info(f"Dataset Size: {len(train_dataset)} | Batches per Epoch: {len(train_dataloader)}")

    # =========================================================================
    # 3. Model
    # =========================================================================
    logger.info(">>> Initializing VLA (DINOv3)")

    vision_encoder, dino_hidden_size, num_register_tokens, patch_size = ModelFactory.create_vision_encoder(
        config.model.vision_encoder.checkpoint_path,
        dtype, device,
    )

    feat_layers = list(config.model.vision_encoder.feat_layers)
    num_dino_layers = len(feat_layers)

    # Task condition vector dim (uses DINOv3 hidden_size; controlled by use_task_cond)
    use_task_cond = config.model.get('use_task_cond', False)
    task_cond_dim = dino_hidden_size if use_task_cond else None
    logger.info(f"Task Condition: {'ENABLED' if use_task_cond else 'DISABLED'}"
                + (f" (dim={task_cond_dim}, dir={config.dataset.get('task_cond_dir', None)})" if use_task_cond else ""))

    # Future feature prediction config (logging)
    ff_cfg = config.model.get('future_feat', {})
    use_future_feat = ff_cfg.get('enabled', False) if ff_cfg else False
    logger.info(f"Future-Feat Pred: {'ENABLED' if use_future_feat else 'DISABLED'}"
                + (f" (target_layer={ff_cfg.get('target_layer', -1)}, "
                   f"lambda={config.training.get('lambda_future_feat', 0.0)})" if use_future_feat else ""))

    action_model = ModelFactory.create_action_model(
        config,
        dino_hidden_size=dino_hidden_size,
        num_dino_layers=num_dino_layers,
        task_cond_dim=task_cond_dim,
        patch_size=patch_size,
    )

    action_model.to(device, dtype=dtype)
    action_model.train()

    count_parameters(action_model, model_name="Action Model (Trainable)")

    train_config_dict = build_train_config_from_yaml(config)

    model = VLAWrapper(
        vision_encoder=vision_encoder,
        action_model=action_model,
        time_sampler=config.training.time_sampler,
        feat_layers=feat_layers,
        include_cls_register=config.model.vision_encoder.include_cls_register,
        num_register_tokens=num_register_tokens,
        device=device,
        dtype=dtype,
        norm_stats_path=args.norm_stats_path,
        norm_stats_key=config.dataset.get('norm_stats_key', 'robotwin2'),
        train_config=train_config_dict,
        future_feat_target_layer=ff_cfg.get('target_layer', -1) if ff_cfg else -1,
        worldlens_target_layer=worldlens_cfg.get('dino_target_layer', -4) if worldlens_cfg else -4,
        vision_encode_batch_size=config.model.vision_encoder.get('encode_batch_size', None),
    )

    # =========================================================================
    # 4. Optimizer / Scheduler
    # =========================================================================
    optimizer_steps_per_epoch = max(1, len(train_dataloader) // grad_accum_steps)
    total_optimizer_steps = max(1, epochs * optimizer_steps_per_epoch)
    optimizer, scheduler, qformer_parameters, qformer_group_index = \
        build_optimizer_and_scheduler(
            action_model, lr, lr_min, config.training.betas,
            config.training.weight_decay, total_optimizer_steps,
            qformer_lr_scale=worldlens_qformer_lr_scale)
    action_projector_parameters = [
        parameter for name, parameter in action_model.named_parameters()
        if parameter.requires_grad and name.startswith("worldlens_action_projector.")
    ]
    worldlens_branch_parameters = [
        parameter for name, parameter in action_model.named_parameters()
        if name.startswith(("worldlens_world_encoder", "worldlens_action_projector"))
    ]
    if use_worldlens and not worldlens_branch_parameters:
        raise RuntimeError("WorldLens is enabled but no worldlens_* trainable parameters were found")
    worldlens_gradient_parameter_groups = build_worldlens_gradient_parameter_groups(action_model)

    worldlens_warmup_steps = int(round(total_optimizer_steps * worldlens_warmup_ratio))

    logger.info(
        f"Optimizer LR groups: base={optimizer.param_groups[0]['lr']:.2e}, "
        f"Q-Former={optimizer.param_groups[qformer_group_index]['lr']:.2e}; "
        f"final base={lr_min:.2e}, "
        f"final Q-Former={lr_min * worldlens_qformer_lr_scale:.2e}")
    if use_worldlens:
        logger.info(
            f"WorldLens lambda schedule: warmup={worldlens_warmup_steps}, "
            f"total={total_optimizer_steps} optimizer steps")

    # =========================================================================
    # 5. Load checkpoint: --init_from (new stage) or --resume (interrupted run)
    # =========================================================================
    start_epoch = 0
    global_step = 0
    previous_worldlens_weight_phase = None

    if args.init_from:
        # New training stage (e.g. stage-2 low-lr phase): load ONLY model weights.
        # Optimizer/scheduler stay fresh so the lr schedule restarts from --config.
        if not os.path.exists(args.init_from):
            raise FileNotFoundError(f"Init checkpoint not found: {args.init_from}")

        logger.info(f">>> Initializing weights from {args.init_from} "
                    f"(fresh optimizer + lr schedule from config)")
        ckpt = torch.load(args.init_from, map_location='cpu', weights_only=False)

        msg = action_model.load_state_dict(ckpt['model_state_dict'], strict=True)
        logger.info(f"Model loaded (init_from epoch={ckpt.get('epoch', '?')}). "
                    f"missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")
        logger.info(f"Starting new stage: lr={lr:.2e} -> {lr_min:.2e}, epochs={epochs}")

    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")

        logger.info(f">>> Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)

        msg = action_model.load_state_dict(ckpt['model_state_dict'], strict=True)
        logger.info(f"Model loaded. missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)}")

        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        start_epoch = ckpt['epoch']
        global_step = ckpt['global_step']
        if worldlens_batch_sampler is not None:
            sampler_state = ckpt.get('worldlens_batch_sampler_state')
            if sampler_state is None:
                raise KeyError(
                    "WorldLens resume requires worldlens_batch_sampler_state")
            worldlens_batch_sampler.load_state_dict(sampler_state)
        logger.info(f"Resumed at epoch={start_epoch}, global_step={global_step}, "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}")

    # =========================================================================
    # 6. Training Loop
    # =========================================================================
    worldlens_health = WorldLensHealthMonitor(
        enabled=use_worldlens and float(config.training.get('worldlens_sample_ratio', 0.25)) > 0,
        max_empty_batches=config.training.get('worldlens_max_empty_batches', 100))

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_save_dir = os.path.join(args.save_dir, f"sft_{timestamp}")
    os.makedirs(run_save_dir, exist_ok=True)

    OmegaConf.save(config, os.path.join(run_save_dir, "config.yaml"))
    logger.info(f"Checkpoints will be saved to: {run_save_dir}")

    loss_logger = LossLogger(log_dir=os.path.join(run_save_dir, "log"))

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        batches_seen = 0
        optimizer.zero_grad()
        start_time = time.time()
        last_iteration_end = start_time
        update_window_start = start_time
        update_window_data_time = 0.0
        update_window_scales = []
        epoch_worldlens_task_counts = Counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for step, batch in enumerate(train_dataloader):
            batch_ready_time = time.time()
            update_window_data_time += batch_ready_time - last_iteration_end
            if batch.get('evolution_scales') is not None:
                update_window_scales.extend(batch['evolution_scales'].tolist())
            if (batch.get('evolution_batch_indices') is not None
                    and batch.get('task_name') is not None):
                for batch_index in batch['evolution_batch_indices'].tolist():
                    epoch_worldlens_task_counts[str(batch['task_name'][batch_index])] += 1
            worldlens_weight, worldlens_weight_phase = compute_worldlens_weight(
                global_step + 1,
                lambda_worldlens_max,
                worldlens_warmup_steps)
            if worldlens_weight_phase != previous_worldlens_weight_phase:
                logger.info(
                    "WorldLens weight phase=%d at optimizer step %d: lambda=%.6f",
                    worldlens_weight_phase, global_step + 1, worldlens_weight)
                previous_worldlens_weight_phase = worldlens_weight_phase
            with torch.amp.autocast('cuda', dtype=dtype):
                loss, info_dic = model(batch, worldlens_weight=worldlens_weight)
                loss = loss / grad_accum_steps

            worldlens_health.check(batch, info_dic)

            loss_base_tensor = info_dic.pop('_loss_base_tensor', None)
            loss_worldlens_tensor = info_dic.pop('_loss_worldlens_tensor', None)
            is_update_boundary = (step + 1) % grad_accum_steps == 0
            run_grad_diagnostics = (
                use_worldlens
                and info_dic.get('worldlens_sample_count', 0) > 0
                and should_run_worldlens_grad_diagnostics(
                    global_step + 1, is_update_boundary,
                    worldlens_grad_diagnostics_interval))
            grad_diagnostics = {
                'grad_cos_shared': float('nan'),
                'grad_norm_base_shared': float('nan'),
                'grad_norm_worldlens_shared': float('nan'),
                'weighted_grad_ratio': float('nan'),
                'qformer_grad_norm': float('nan'),
                'action_projector_grad_norm': float('nan'),
                'qformer_action_projector_grad_ratio': float('nan'),
                'qformer_param_norm': float('nan'),
                'qformer_update_norm': float('nan'),
                'qformer_update_ratio': float('nan'),
                'qformer_changed_element_fraction': float('nan'),
                'action_projector_param_norm': float('nan'),
                'action_projector_update_norm': float('nan'),
                'action_projector_update_ratio': float('nan'),
                'action_projector_changed_element_fraction': float('nan'),
                'qformer_action_projector_update_ratio': float('nan'),
            }
            if run_grad_diagnostics:
                grad_diagnostics = compute_shared_gradient_diagnostics(
                    loss_base_tensor, loss_worldlens_tensor,
                    action_model.parameters(), worldlens_weight,
                    parameter_groups=worldlens_gradient_parameter_groups)

            if not torch.isfinite(loss.detach()).all():
                raise FloatingPointError(
                    f"Non-finite training loss at epoch={epoch + 1}, step={step + 1}: {info_dic}")

            loss.backward()

            qformer_snapshot = None
            action_projector_snapshot = None
            if run_grad_diagnostics:
                qformer_grad_norm = parameter_grad_norm(qformer_parameters)
                action_projector_grad_norm = parameter_grad_norm(
                    action_projector_parameters)
                grad_diagnostics.update({
                    'qformer_grad_norm': qformer_grad_norm,
                    'action_projector_grad_norm': action_projector_grad_norm,
                    'qformer_action_projector_grad_ratio': (
                        qformer_grad_norm / action_projector_grad_norm
                        if action_projector_grad_norm > 1e-12 else float('nan')),
                })
                qformer_snapshot = snapshot_parameters(qformer_parameters)
                action_projector_snapshot = snapshot_parameters(
                    action_projector_parameters)

            current_step_loss = loss.item() * grad_accum_steps
            epoch_loss += current_step_loss
            batches_seen += 1

            if (step + 1) % grad_accum_steps == 0:
                worldlens_branch_grad_norm = parameter_grad_norm(worldlens_branch_parameters)
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    action_model.parameters(), max_norm=grad_clip_norm)
                grad_norm = float(grad_norm_tensor.detach().float().item())
                if not np.isfinite(grad_norm):
                    raise FloatingPointError(
                        f"Non-finite gradient norm at epoch={epoch + 1}, step={step + 1}")
                optimizer.step()
                if run_grad_diagnostics:
                    qformer_update = parameter_update_diagnostics(
                        qformer_parameters, qformer_snapshot)
                    action_projector_update = parameter_update_diagnostics(
                        action_projector_parameters, action_projector_snapshot)
                    grad_diagnostics.update({
                        'qformer_param_norm': qformer_update['param_norm'],
                        'qformer_update_norm': qformer_update['update_norm'],
                        'qformer_update_ratio': qformer_update['update_ratio'],
                        'qformer_changed_element_fraction': (
                            qformer_update['changed_element_fraction']),
                        'action_projector_param_norm': (
                            action_projector_update['param_norm']),
                        'action_projector_update_norm': (
                            action_projector_update['update_norm']),
                        'action_projector_update_ratio': (
                            action_projector_update['update_ratio']),
                        'action_projector_changed_element_fraction': (
                            action_projector_update['changed_element_fraction']),
                        'qformer_action_projector_update_ratio': (
                            qformer_update['update_ratio']
                            / action_projector_update['update_ratio']
                            if action_projector_update['update_ratio'] > 1e-12
                            else float('nan')),
                    })
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                current_lr = optimizer.param_groups[0]['lr']
                current_qformer_lr = optimizer.param_groups[
                    qformer_group_index]['lr']
                scale_mean = float(np.mean(update_window_scales)) if update_window_scales else 0.0
                scale_min = float(min(update_window_scales)) if update_window_scales else 0.0
                scale_max = float(max(update_window_scales)) if update_window_scales else 0.0
                runtime_info = dict(info_dic)
                runtime_info.update({
                    'lambda_worldlens_ratio': (
                        worldlens_weight / lambda_worldlens_max
                        if lambda_worldlens_max > 0.0 else 0.0),
                    'worldlens_weight_phase': worldlens_weight_phase,
                    'learning_rate': current_lr,
                    'qformer_learning_rate': current_qformer_lr,
                    'grad_norm': grad_norm,
                    'worldlens_branch_grad_norm': worldlens_branch_grad_norm,
                    **grad_diagnostics,
                    'update_time_s': time.time() - update_window_start,
                    'data_time_s': update_window_data_time,
                    'worldlens_scale_mean': scale_mean,
                    'worldlens_scale_min': scale_min,
                    'worldlens_scale_max': scale_max,
                    **{
                        f'worldlens_scale_{scale}_count': update_window_scales.count(scale)
                        for scale in (1, 2, 4, 8, 16)
                    },
                    'gpu_peak_allocated_gb': (
                        torch.cuda.max_memory_allocated() / (1024 ** 3)
                        if torch.cuda.is_available() else 0.0),
                    'gpu_peak_reserved_gb': (
                        torch.cuda.max_memory_reserved() / (1024 ** 3)
                        if torch.cuda.is_available() else 0.0),
                })
                loss_logger.log(
                    epoch + 1, step + 1, global_step, current_step_loss, runtime_info)

                if global_step % 20 == 0:
                    log_msg = (
                        f"Epoch [{epoch+1}/{epochs}] "
                        f"Step [{step+1}/{len(train_dataloader)}] "
                        f"Loss: {current_step_loss:.4f} "
                        f"Flow: {info_dic['loss_mse']:.4f} "
                        f"LR: {current_lr:.2e} "
                    )
                    if use_future_feat:
                        log_msg += f"FutureFeat: {info_dic.get('loss_future_feat', 0.0):.4f} "
                    if use_worldlens:
                        log_msg += (
                            f"WorldLens: {info_dic.get('loss_worldlens', 0.0):.4f} "
                            f"Lambda: {info_dic.get('lambda_worldlens', 0.0):.4f} "
                            f"PosSim: {info_dic.get('pos_sim', 0.0):.4f} "
                            f"NegSim: {info_dic.get('negative_sim', 0.0):.4f} "
                            f"WorldLens/Base: {info_dic.get('worldlens_base_ratio', 0.0):.3f} "
                            f"FlowExec: {info_dic.get('loss_flow_executed', float('nan')):.4f} "
                            f"CandAcc: {info_dic.get('candidate_acc', float('nan')):.3f} "
                            f"SameAcc/CrossAcc:"
                            f"{info_dic.get('same_episode_acc', float('nan')):.2f}/"
                            f"{info_dic.get('cross_episode_acc', float('nan')):.2f} "
                            f"Exec/TailAcc:"
                            f"{info_dic.get('candidate_acc_executed', float('nan')):.2f}/"
                            f"{info_dic.get('candidate_acc_tail', float('nan')):.2f} "
                            f"L2Energy[A/W]:"
                            f"{info_dic.get('action_logsig_l2_energy_fraction', float('nan')):.2f}/"
                            f"{info_dic.get('world_logsig_l2_energy_fraction', float('nan')):.2f} "
                            f"WStd: {info_dic.get('world_residual_std', 0.0):.3f} "
                            f"AStd: {info_dic.get('action_residual_std', 0.0):.3f} "
                            f"Samples: {info_dic.get('worldlens_sample_count', 0)} "
                            f"ScaleCounts: "
                            f"1:{runtime_info['worldlens_scale_1_count']}/"
                            f"2:{runtime_info['worldlens_scale_2_count']}/"
                            f"4:{runtime_info['worldlens_scale_4_count']}/"
                            f"8:{runtime_info['worldlens_scale_8_count']}/"
                            f"16:{runtime_info['worldlens_scale_16_count']} ")
                    if run_grad_diagnostics:
                        log_msg += (
                            f"GradCos: {grad_diagnostics['grad_cos_shared']:.3f} "
                            f"GradCos9_10: {grad_diagnostics.get('grad_cos_b9_10', float('nan')):.3f} "
                            f"WeightedGradRatio: "
                            f"{grad_diagnostics['weighted_grad_ratio']:.3f} "
                            f"QFGrad: {grad_diagnostics['qformer_grad_norm']:.3f} "
                            f"QFUpdate: {grad_diagnostics['qformer_update_ratio']:.2e} "
                            f"QFChanged: "
                            f"{grad_diagnostics['qformer_changed_element_fraction']:.2f} "
                            f"QF/ActionProjUpdate: "
                            f"{grad_diagnostics['qformer_action_projector_update_ratio']:.3f} ")
                    log_msg += (
                        f"GradNorm: {grad_norm:.3f} "
                        f"WorldLensBranchGrad: {worldlens_branch_grad_norm:.3f} "
                        f"UpdateTime: {runtime_info['update_time_s']:.2f}s "
                        f"DataTime: {runtime_info['data_time_s']:.2f}s "
                        f"GPUPeak: {runtime_info['gpu_peak_allocated_gb']:.1f}GB")
                    logger.info(log_msg)

                last_iteration_end = time.time()
                update_window_start = last_iteration_end
                update_window_data_time = 0.0
                update_window_scales = []
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                if args.max_steps is not None and global_step >= args.max_steps:
                    logger.info(f"Reached --max_steps={args.max_steps}; stopping early.")
                    break
            else:
                last_iteration_end = time.time()

        avg_loss = epoch_loss / max(batches_seen, 1)
        elapsed = time.time() - start_time
        logger.info(f"=== Epoch {epoch+1} Completed. Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s ===")

        if use_worldlens and epoch_worldlens_task_counts:
            sampling_total = sum(epoch_worldlens_task_counts.values())
            sampling_counts = dict(sorted(epoch_worldlens_task_counts.items()))
            sampling_fractions = {
                task_name: count / sampling_total
                for task_name, count in sampling_counts.items()
            }
            nonzero_counts = list(sampling_counts.values())
            sampling_audit = {
                'epoch': epoch + 1,
                'total_worldlens_samples': sampling_total,
                'task_counts': sampling_counts,
                'task_fractions': sampling_fractions,
                'max_min_count_ratio': (
                    max(nonzero_counts) / min(nonzero_counts)
                    if nonzero_counts else float('nan')),
            }
            sampling_audit_path = os.path.join(
                run_save_dir, 'log', f'worldlens_sampling_epoch_{epoch + 1:03d}.json')
            with open(sampling_audit_path, 'w', encoding='utf-8') as audit_file:
                json.dump(sampling_audit, audit_file, indent=2, sort_keys=True)
            logger.info(
                "WorldLens sampling audit epoch %d: total=%d task_counts=%s max/min=%.3f",
                epoch + 1,
                sampling_total,
                sampling_counts,
                sampling_audit['max_min_count_ratio'],
            )

        if not args.no_save and ((epoch + 1) % save_interval_epoch == 0 or (epoch + 1) == epochs):
            ckpt_name = (f"checkpoint_{checkpoint_tag}_epoch_{epoch+1}.pt"
                         if checkpoint_tag else f"checkpoint_epoch_{epoch+1}.pt")
            ckpt_path = os.path.join(run_save_dir, ckpt_name)
            save_dict = {
                'epoch': epoch + 1,
                'global_step': global_step,
                'model_state_dict': action_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
            }
            if worldlens_batch_sampler is not None:
                save_dict['worldlens_batch_sampler_state'] = (
                    worldlens_batch_sampler.state_dict())
            # A preemptible Slurm job can be terminated while torch.save is
            # writing. Keep incomplete files outside the *.pt auto-resume
            # pattern, then publish the checkpoint atomically.
            temporary_ckpt_path = f"{ckpt_path}.tmp.{os.getpid()}"
            try:
                torch.save(save_dict, temporary_ckpt_path)
                os.replace(temporary_ckpt_path, ckpt_path)
            finally:
                if os.path.exists(temporary_ckpt_path):
                    os.remove(temporary_ckpt_path)
            logger.info(f"Saved checkpoint to {ckpt_path}")

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    logger.info("Training Complete.")
