"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""


import sys
import math
from typing import Iterable

import torch
import torch.amp
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..da import prepare_student_batch
from ..da.mean_teacher import normalize, lpld_kl_loss
from ..misc import MetricLogger, SmoothedValue, dist_utils


def _unpack_student_batch(batch):
    """prepare_student_batch → images, targets, n_boxes, lpl_batch."""
    if batch[0] is None:
        return None, None, 0, None
    if len(batch) == 3:
        return batch[0], batch[1], batch[2], None
    return batch[0], batch[1], batch[2], batch[3]


def _maybe_add_lpl_kl(outputs, lpl_batch, da, tgt_loss, loss_dict):
    if not (da is not None and da.lpld_soft):
        return tgt_loss
    lpl_term = lpld_kl_loss(outputs, lpl_batch, da)
    if lpl_term is None:
        return tgt_loss
    loss_dict['tgt_lpl_kl'] = lpl_term.detach()
    return tgt_loss + lpl_term


def _batch_image_ids(targets):
    """COCO image_id list aligned with the image batch (for expert-cache lookup)."""
    ids = []
    for t in targets:
        if 'image_id' not in t:
            raise KeyError('target batch missing image_id (required for da.etf/da.tepls)')
        ids.append(int(t['image_id'].item()))
    return ids


def _region_mix_backward(batch, scaler, model, criterion, metas, da, loss_dict, device):
    """Same extra forward and source-GT exposure in all SCRM control arms."""
    if batch is None or batch[0] is None:
        return
    images, targets, _ = batch
    model.train()
    with torch.autocast(device_type=torch.device(device).type, enabled=scaler is not None):
        outputs = model(images, targets=targets)
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        terms = criterion(outputs, targets, **metas)
        loss = sum(terms.values()) * da.region_mix_weight
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    loss_dict.update({f'region_{key}': value.detach()*da.region_mix_weight
                      for key,value in terms.items()})


def _teacher_queries(ema, images_01, device):
    """Optional eval-only query extraction; never update teacher BN buffers."""
    images = normalize(images_01.to(device))
    was_training = ema.module.training
    ema.module.eval()
    try:
        with torch.no_grad():
            return ema.module(images, return_query=True)
    finally:
        ema.module.train(was_training)


def _target_student(scaler, model, ema, postprocessor, target_loader, da, device):
    """Teacher pseudo labels, then a student forward that keeps its graph.

    Returns (stu_out, pseudo, n_boxes, lpl_batch, tea_out).
    ``tea_out`` is set only when ``da.etjc`` (needs teacher queries).
    """
    images, targets = target_loader.next()
    images = images.to(device)
    need_ids = bool(getattr(da, 'etf', False) or getattr(da, 'tepls', False))
    image_ids = _batch_image_ids(targets) if need_ids else None
    flipped_flags = (
        [bool(t.get('flipped', torch.tensor([False])).item()) for t in targets]
        if need_ids else None)
    tea_out = None
    if da.etjc_module is not None:
        da.etjc_module.diagnostics = {}
    with torch.no_grad():
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                batch = prepare_student_batch(
                    ema.module, postprocessor, images, da,
                    image_ids=image_ids, flipped_flags=flipped_flags)
                if getattr(da, 'etjc', False):
                    tea_out = da.etjc_teacher_outputs
        else:
            batch = prepare_student_batch(
                ema.module, postprocessor, images, da,
                image_ids=image_ids, flipped_flags=flipped_flags)
            if getattr(da, 'etjc', False):
                tea_out = da.etjc_teacher_outputs
    student_images, pseudo_targets, n_boxes, lpl_batch = _unpack_student_batch(batch)
    if student_images is None:
        return None, None, 0, None, None
    model.train()
    if scaler is not None:
        with torch.autocast(device_type=str(device), cache_enabled=True):
            outputs = model(student_images, targets=pseudo_targets)
    else:
        outputs = model(student_images, targets=pseudo_targets)
    return outputs, pseudo_targets, n_boxes, lpl_batch, tea_out


def _merge_proto_losses(da, src_outputs, tgt_outputs, tea_outputs=None):
    """DATR PrototypeAlign and/or ETS ETJC losses."""
    losses = {}
    if da.prototype_align and da.align is not None:
        losses.update(da.align(
            src_outputs['query'], src_outputs['pred_logits'],
            tgt_outputs['query'], tgt_outputs['pred_logits']))
    if da.etjc and da.etjc_module is not None:
        tea_q = tea_l = None
        if tea_outputs is not None:
            tea_q = tea_outputs.get('query')
            tea_l = tea_outputs.get('pred_logits')
        losses.update(da.etjc_module(
            src_outputs['query'], src_outputs['pred_logits'],
            tgt_outputs['query'], tgt_outputs['pred_logits'],
            tea_q, tea_l))
    return losses


def _sat_losses(da, criterion, source, source_targets, target, target_targets, epoch):
    module = getattr(da, 'sat_align_module', None)
    if module is None:
        return {}
    with torch.no_grad():
        si = criterion.matcher(source, source_targets, epoch=epoch)['indices']
        ti = (criterion.matcher(target, target_targets, epoch=epoch)['indices']
              if target is not None else None)
    with torch.autocast(device_type=source['query'].device.type, enabled=False):
        losses = module(source, source_targets, si, target, target_targets, ti, epoch=epoch)
        if losses and torch.is_grad_enabled():
            queries = [source['query']] + ([target['query']] if target is not None else [])
            grads = torch.autograd.grad(sum(losses.values()), queries, retain_graph=True,
                                        allow_unused=True)
            module.diagnostics['expert_aux_query_grad'] = float(torch.stack([
                g.detach().float().norm() for g in grads if g is not None]).norm())
        return losses


def _add_target_loss(scaler, model, ema, criterion, postprocessor, target_loader, da, metas, loss_dict, device):
    """Backward the fixed-threshold pseudo-label loss. Source loss is already backwarded."""
    images, targets = target_loader.next()
    images = images.to(device)
    need_ids = bool(getattr(da, 'etf', False) or getattr(da, 'tepls', False))
    image_ids = _batch_image_ids(targets) if need_ids else None
    flipped_flags = (
        [bool(t.get('flipped', torch.tensor([False])).item()) for t in targets]
        if need_ids else None)
    with torch.no_grad():
        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                batch = prepare_student_batch(
                    ema.module, postprocessor, images, da,
                    image_ids=image_ids, flipped_flags=flipped_flags)
        else:
            batch = prepare_student_batch(
                ema.module, postprocessor, images, da,
                image_ids=image_ids, flipped_flags=flipped_flags)
    student_images, pseudo_targets, n_boxes, lpl_batch = _unpack_student_batch(batch)
    if student_images is None:
        return loss_dict, 0

    model.train()
    if scaler is not None:
        with torch.autocast(device_type=str(device), cache_enabled=True):
            outputs = model(student_images, targets=pseudo_targets)
        with torch.autocast(device_type=str(device), enabled=False):
            tgt_loss_dict = criterion(outputs, pseudo_targets, **metas)
            tgt_loss = sum(tgt_loss_dict.values()) * da.pseudo_loss_weight
            tgt_loss = _maybe_add_lpl_kl(outputs, lpl_batch, da, tgt_loss, loss_dict)
        term = _vpa(da, ((outputs['query'], outputs['pred_logits']),))
        if term is not None:
            tgt_loss = tgt_loss + term
            loss_dict['loss_vpa'] = term.detach()
        scaler.scale(tgt_loss).backward()
    else:
        outputs = model(student_images, targets=pseudo_targets)
        tgt_loss_dict = criterion(outputs, pseudo_targets, **metas)
        tgt_loss = sum(tgt_loss_dict.values()) * da.pseudo_loss_weight
        tgt_loss = _maybe_add_lpl_kl(outputs, lpl_batch, da, tgt_loss, loss_dict)
        term = _vpa(da, ((outputs['query'], outputs['pred_logits']),))
        if term is not None:
            tgt_loss = tgt_loss + term
            loss_dict['loss_vpa'] = term.detach()
        tgt_loss.backward()

    for key, value in tgt_loss_dict.items():
        loss_dict[f'tgt_{key}'] = value.detach() * da.pseudo_loss_weight
    return loss_dict, n_boxes


def _empty_targets(images):
    """No boxes, so denoising is skipped and the matcher is never called."""
    device = images.device
    targets = []
    for _ in range(images.shape[0]):
        targets.append({
            'labels': torch.zeros((0,), dtype=torch.int64, device=device),
            'boxes': torch.zeros((0, 4), device=device),
        })
    return targets


def _vpa(da, pairs):
    if da is None or da.visual is None:
        return None
    terms = [da.visual.align(query, logits) for query, logits in pairs if query is not None]
    if not terms:
        return None
    return sum(terms) / len(terms)


def _burn_align(scaler, model, outputs, target_loader, da, device):
    """Student forward on unlabeled target images. Detection loss stays on the source."""
    images, _ = target_loader.next()
    images = normalize(images.to(device))
    model.train()
    if scaler is not None:
        with torch.autocast(device_type=str(device), cache_enabled=True):
            tgt_outputs = model(images, targets=_empty_targets(images))
    else:
        tgt_outputs = model(images, targets=_empty_targets(images))
    with torch.autocast(device_type=str(device), enabled=False):
        align_dict = da.align(
            outputs['query'], outputs['pred_logits'],
            tgt_outputs['query'], tgt_outputs['pred_logits'])
        term = _vpa(da, (
            (outputs['query'], outputs['pred_logits']),
            (tgt_outputs['query'], tgt_outputs['pred_logits']),
        ))
    if term is not None:
        align_dict['loss_vpa'] = term
    return align_dict


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler :Warmup = kwargs.get('lr_warmup_scheduler', None)
    da = kwargs.get('da', None)
    target_loader = kwargs.get('target_loader', None)
    postprocessor = kwargs.get('postprocessor', None)
    use_mean_teacher = da is not None and da.mean_teacher and target_loader is not None
    in_burn = (
        da is not None and da.burn_epochs > 0
        and epoch < da.burn_epochs and target_loader is not None
    )
    if da is not None:
        da.current_epoch = epoch
        if getattr(da, 'sat_align_module', None) is not None:
            da.sat_align_module.train()
        if da.etjc_module is not None:
            da.etjc_module.current_epoch = epoch
        if da.etf and not in_burn:
            on = da.etf_enabled_for_epoch()
            print(
                f'     ## ETF epoch {epoch}: '
                f'{"ON" if on else "OFF (annealed → teacher-only PL)"} '
                f'[fuse_epochs={da.etf_fuse_epochs}, '
                f'uni_e={da.etf_uni_expert_thr}, uni_t={da.etf_uni_teacher_thr}, '
                f'max_area={da.etf_expert_max_area}] ##'
            )
        if da.etjc and not in_burn and da.etjc_module is not None:
            on = da.etjc_module.enabled_for_epoch()
            print(
                f'     ## ETJC epoch {epoch}: '
                f'{"ON" if on else "OFF (before start_epoch)"} '
                f'[start={da.etjc_module.start_epoch}] ##'
            )
    offset = da.lr_epoch_offset if da is not None else 0

    cur_iters = (epoch - offset) * len(data_loader)
    if da is not None and da.style_align:
        schedule = dist_utils.de_parallel(model).backbone.style_rectifier
        schedule.configure_epoch_length(len(data_loader))
        if ema is not None:
            schedule.copy_statistics_to(ema.module.backbone.style_rectifier)
    style_diag_interval = kwargs.get('style_diagnostic_interval', 0)

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))
        pseudo_n = None
        region_batch = None
        if use_mean_teacher and not in_burn and getattr(da, 'region_mix', False):
            from ..da.region_mix import build_region_mix
            # Peek is consumed by the usual MT branch later in this step.
            # Read images only; target annotations never reach the mixer.
            context_images = target_loader.peek()[0]
            region_batch = build_region_mix(samples, targets, context_images, da, global_step)
            metric_logger.update(**region_batch[2])

        style = None
        if da is not None and da.style_align:
            backbone = dist_utils.de_parallel(model).backbone
            style = backbone.style_rectifier
            # Optional telemetry only: no random operations or BN state updates.
            diagnostic = style_diag_interval > 0 and i % style_diag_interval == 0
            if diagnostic:
                style.arm_diagnostics()
            style_images, _ = (target_loader.next() if in_burn and not da.prototype_align
                               else target_loader.peek())
            backbone.observe_style(samples, normalize(style_images.to(device)),
                diagnostic_teacher=ema.module.backbone if diagnostic and ema is not None else None)
            style_strength_used = float(style.effective_strength())

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print(outputs['pred_boxes'])
                state = model.state_dict()
                new_state = {}
                for key, value in model.state_dict().items():
                    # Replace 'module' with 'model' in each key
                    new_key = key.replace('module.', '')
                    # Add the updated key-value pair to the state dictionary
                    state[new_key] = value
                new_state['model'] = state
                dist_utils.save_on_master(new_state, "./NaN.pth")

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            if use_mean_teacher and da.self_anchoring and not in_burn:
                da.anchor.update_source(
                    model.backbone.last_semantic, targets, tuple(samples.shape[-2:]))
            if in_burn:
                if da.visual is not None:
                    da.visual.observe_source(samples, targets)
                if da.prototype_align:
                    align_dict = _burn_align(
                        scaler, model, outputs, target_loader, da, device)
                    loss = loss + sum(align_dict.values())
                    for key, value in align_dict.items():
                        loss_dict[key] = value.detach()
                scaler.scale(loss).backward()
            elif use_mean_teacher and (da.prototype_align or da.etjc or getattr(da, 'sat_align_module', None) is not None):
                if da.visual is not None:
                    da.visual.observe_source(samples, targets)
                tgt_outputs, pseudo_targets, pseudo_n, lpl_batch, tea_out = _target_student(
                    scaler, model, ema, postprocessor, target_loader, da, device)
                if tgt_outputs is not None:
                    with torch.autocast(device_type=str(device), enabled=False):
                        tgt_loss_dict = criterion(tgt_outputs, pseudo_targets, **metas)
                        align_dict = _merge_proto_losses(da, outputs, tgt_outputs, tea_out)
                        term = _vpa(da, (
                            (outputs['query'], outputs['pred_logits']),
                            (tgt_outputs['query'], tgt_outputs['pred_logits']),
                        ))
                    if term is not None:
                        align_dict['loss_vpa'] = term
                    tgt_loss = sum(tgt_loss_dict.values()) * da.pseudo_loss_weight
                    tgt_loss = _maybe_add_lpl_kl(tgt_outputs, lpl_batch, da, tgt_loss, loss_dict)
                    loss = loss + tgt_loss + sum(align_dict.values())
                    for key, value in tgt_loss_dict.items():
                        loss_dict[f'tgt_{key}'] = value.detach() * da.pseudo_loss_weight
                    for key, value in align_dict.items():
                        loss_dict[key] = value.detach()
                sat_losses = _sat_losses(da, criterion, outputs, targets,
                                         tgt_outputs, pseudo_targets, epoch)
                loss = loss + sum(sat_losses.values())
                loss_dict.update({k: v.detach() for k, v in sat_losses.items()})
                scaler.scale(loss).backward()
            else:
                if da is not None and da.visual is not None:
                    da.visual.observe_source(samples, targets)
                    term = _vpa(da, ((outputs['query'], outputs['pred_logits']),))
                    if term is not None:
                        loss = loss + term
                        loss_dict['loss_vpa'] = term.detach()
                scaler.scale(loss).backward()
                if use_mean_teacher:
                    loss_dict, pseudo_n = _add_target_loss(
                        scaler, model, ema, criterion, postprocessor, target_loader,
                        da, metas, loss_dict, device)

            _region_mix_backward(region_batch, scaler, model, criterion, metas, da, loss_dict, device)
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    ([p for group in optimizer.param_groups for p in group['params']]
                     if da is not None and getattr(da, 'sat_align_module', None) is not None
                     else model.parameters()), max_norm)
                if da is not None and getattr(da, 'sat_align_module', None) is not None:
                    sat = da.sat_align_module
                    def grad_norm(parameters):
                        norms = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
                        return float(torch.stack(norms).norm()) if norms else 0.
                    sat.diagnostics['expert_projection_grad'] = grad_norm(sat.proj.parameters())

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)

            loss : torch.Tensor = sum(loss_dict.values())
            optimizer.zero_grad()
            if use_mean_teacher and da.self_anchoring and not in_burn:
                da.anchor.update_source(
                    model.backbone.last_semantic, targets, tuple(samples.shape[-2:]))
            if in_burn:
                if da.visual is not None:
                    da.visual.observe_source(samples, targets)
                if da.prototype_align:
                    align_dict = _burn_align(
                        None, model, outputs, target_loader, da, device)
                    loss = loss + sum(align_dict.values())
                    for key, value in align_dict.items():
                        loss_dict[key] = value.detach()
            elif use_mean_teacher and (da.prototype_align or da.etjc or getattr(da, 'sat_align_module', None) is not None):
                if da.visual is not None:
                    da.visual.observe_source(samples, targets)
                tgt_outputs, pseudo_targets, pseudo_n, lpl_batch, tea_out = _target_student(
                    None, model, ema, postprocessor, target_loader, da, device)
                if tgt_outputs is not None:
                    tgt_loss_dict = criterion(tgt_outputs, pseudo_targets, **metas)
                    align_dict = _merge_proto_losses(da, outputs, tgt_outputs, tea_out)
                    term = _vpa(da, (
                        (outputs['query'], outputs['pred_logits']),
                        (tgt_outputs['query'], tgt_outputs['pred_logits']),
                    ))
                    if term is not None:
                        align_dict['loss_vpa'] = term
                    tgt_loss = sum(tgt_loss_dict.values()) * da.pseudo_loss_weight
                    tgt_loss = _maybe_add_lpl_kl(tgt_outputs, lpl_batch, da, tgt_loss, loss_dict)
                    loss = loss + tgt_loss + sum(align_dict.values())
                    for key, value in tgt_loss_dict.items():
                        loss_dict[f'tgt_{key}'] = value.detach() * da.pseudo_loss_weight
                    for key, value in align_dict.items():
                        loss_dict[key] = value.detach()
                sat_losses = _sat_losses(da, criterion, outputs, targets,
                                         tgt_outputs, pseudo_targets, epoch)
                loss = loss + sum(sat_losses.values())
                loss_dict.update({k: v.detach() for k, v in sat_losses.items()})
            elif da is not None and da.visual is not None:
                da.visual.observe_source(samples, targets)
                term = _vpa(da, ((outputs['query'], outputs['pred_logits']),))
                if term is not None:
                    loss = loss + term
                    loss_dict['loss_vpa'] = term.detach()
            loss.backward()
            if use_mean_teacher and not (da.prototype_align or da.etjc or getattr(da, 'sat_align_module', None) is not None) and not in_burn:
                loss_dict, pseudo_n = _add_target_loss(
                    None, model, ema, criterion, postprocessor, target_loader,
                    da, metas, loss_dict, device)

            _region_mix_backward(region_batch, None, model, criterion, metas, da, loss_dict, device)
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    ([p for group in optimizer.param_groups for p in group['params']]
                     if da is not None and getattr(da, 'sat_align_module', None) is not None
                     else model.parameters()), max_norm)
                if da is not None and getattr(da, 'sat_align_module', None) is not None:
                    sat = da.sat_align_module
                    def grad_norm(parameters):
                        norms = [p.grad.detach().float().norm() for p in parameters if p.grad is not None]
                        return float(torch.stack(norms).norm()) if norms else 0.
                    sat.diagnostics['expert_projection_grad'] = grad_norm(sat.proj.parameters())

            optimizer.step()

        # ema
        if style is not None:
            style.commit()
            metric_logger.update(
                dsr_steps=int(style.steps),
                dsr_strength=style_strength_used,
                dsr_domain_gap=float((style.style_mean[0] - style.style_mean[1]).square().mean().sqrt()))
            if diagnostic:
                metric_logger.update(**{k: float(v) for k, v in style.diagnostics.items()})
                style.diagnostics = {}
        if ema is not None:
            ema.update(model)
            if style is not None:
                style.copy_statistics_to(ema.module.backbone.style_rectifier)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        if da is not None and getattr(da, 'sat_align_module', None) is not None and not in_burn:
            metric_logger.update(**da.sat_align_module.diagnostics)
        if pseudo_n is not None:
            metric_logger.update(pseudo_n=pseudo_n)
            if da.sng:
                diagnostics = getattr(criterion, 'sng_diagnostics', {})
                metric_logger.update(**{k: diagnostics.get(k, 0) for k in
                    ('sng_candidates', 'sng_protected_entries', 'sng_negative_entries')})
            if da.sam is not None:
                metric_logger.update(**da.sam.metrics())
            if da.lpld_soft:
                metric_logger.update(lpld_n=da.lpld_mined)
            if da.zoom_in:
                metric_logger.update(zoom_rois=da.zoom_rois, zoom_added=da.zoom_added)
            if da.etf:
                metric_logger.update(etf_on=da.etf_active, etf_img=da.etf_fused)
            if da.tepls:
                metric_logger.update(
                    tepls_n=da.tepls_scored, tepls_sloc=da.tepls_s_loc_mean)
            if da.fglr:
                metric_logger.update(fglr_n=da.fglr_gated)
            if da.cspa:
                metric_logger.update(cspa_n=da.cspa_scaled)
                if getattr(da, 'cspa_mode', '') == 'relative_quality':
                    qs = getattr(da, 'cspa_quality_stats', {})
                    metric_logger.update(**{f'cspa_q_{k}': qs.get(k, 0) for k in (
                        'total', 'accepted', 'expanded', 'shrunk', 'disabled',
                        'candidate_covered', 'disagreement', 'nonfinite',
                        'no_candidate', 'insufficient_advantage')})
                    denom = max(1, qs.get('total', 0))
                    metric_logger.update(cspa_q_accept_rate=qs.get('accepted', 0)/denom,
                                         cspa_q_coverage=qs.get('candidate_covered', 0)/denom)
                g = getattr(da, 'cspa_gamma_tensor', None)
                if g is not None and g.numel():
                    # log first 3 class γ (pad if fewer)
                    for ci in range(min(3, int(g.numel()))):
                        metric_logger.update(**{f'cspa_g{ci}': float(g[ci].item())})
                m_hq = getattr(da, 'cspa_m_hq', None)
                if m_hq is not None and m_hq.numel():
                    for ci in range(min(3, int(m_hq.numel()))):
                        metric_logger.update(**{f'cspa_mhq{ci}': float(m_hq[ci].item())})
            if da.etjc_module is not None:
                metric_logger.update(**da.etjc_module.diagnostics)
        if da is not None and da.anchor is not None:
            metric_logger.update(anchor_n=da.anchor.rescued)

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    # Estimated scales only. Historical xView reference constants are not live GT.
    if da is not None and da.cspa and dist_utils.is_main_process():
        g = getattr(da, 'cspa_gamma_tensor', None)
        if g is not None:
            parts = [f'c{ci}: gamma_hat={float(value):.4f}' for ci, value in enumerate(g)]
            print('     ## CSPA estimates: ' + ' | '.join(parts) + ' ##')
        # RAW (pre-γ) PL vs GT: med(pred/gt)→1 across epochs (GT diagnostic only).
        if getattr(da, 'cspa_probe_raw_live', False) and ema is not None and postprocessor is not None:
            from ..da.cspa_probe_live import probe_raw_pl_gamma_live
            probe_loader = target_loader if target_loader is not None else kwargs.get('target_loader')
            if probe_loader is not None:
                try:
                    probe_raw_pl_gamma_live(
                        ema.module, postprocessor, probe_loader, da, device,
                        epoch=epoch,
                        output_dir=kwargs.get('output_dir'),
                    )
                except Exception as e:
                    # Diagnostic only — never abort stage-2 for probe failures.
                    print(f'     ## CSPA raw γ_live probe FAILED (ignored): {e} ##')
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessor.keys())
    iou_types = coco_evaluator.iou_types
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        results = postprocessor(outputs, orig_target_sizes)

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    return stats, coco_evaluator
