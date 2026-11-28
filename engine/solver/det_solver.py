"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""

import time
import json
import datetime
from functools import partial
from pathlib import Path

import torch

from ..misc import dist_utils, stats

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate
from ..da import CycleLoader, DAConfig
# Optional DA training modules are withheld in the public release.
try:
    from ..da.anchor import ShipAnchor
except ImportError:  # pragma: no cover
    ShipAnchor = None  # type: ignore
try:
    from ..da.prototype_align import PrototypeAlign
except ImportError:  # pragma: no cover
    PrototypeAlign = None  # type: ignore
try:
    from ..da.sam_refine import SamRefiner
except ImportError:  # pragma: no cover
    SamRefiner = None  # type: ignore
try:
    from ..da.visual_proto import VisualProtoAlign
except ImportError:  # pragma: no cover
    VisualProtoAlign = None  # type: ignore
from ..optim.lr_scheduler import FlatCosineLRScheduler, flat_cosine_schedule


class DetSolver(BaseSolver):

    def fit(self, ):
        # The align head is its own optimizer group. Load the checkpoint only
        # after that group exists, or resume fails on the group count.
        resume_path = self.cfg.resume
        self.cfg.resume = None
        self.train()
        self.cfg.resume = resume_path
        args = self.cfg

        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-"*42 + "Start training" + "-"*43)

        for i, (name, param) in enumerate(self.model.named_parameters()):
            if i in [194, 195]:
                print(f"Index {i}: {name} - requires_grad: {param.requires_grad}")

        da = DAConfig(getattr(args, 'yaml_cfg', {}).get('da'))
        if da.norm_mean is not None:
            from ..da.mean_teacher import set_normalize_stats, get_normalize_stats
            set_normalize_stats(da.norm_mean, da.norm_std)
            m, s = get_normalize_stats()
            print(f'     ## TargetNorm: teacher/target normalize mean={list(m)} std={list(s)} ##')
        style = getattr(dist_utils.de_parallel(self.model).backbone, 'style_rectifier', None)
        if da.style_align != (style is not None):
            raise ValueError('Set da.style_align and DINOv3STAs.style_align together')
        if da.style_align:
            print('     ## DSR: weak-view domain statistics; residual STA rectification ##')
        if da.etf:
            from ..da.expert_cache import ExpertCache
            da.expert_cache = ExpertCache(da.expert_cache_path, device=self.device)
            print(
                f'     ## ETF expert cache: {da.expert_cache_path} '
                f'images={da.expert_cache.n_images} boxes={da.expert_cache.n_boxes} ##')
        if da.etjc:
            from ..da.etjc import ETJC
            decoder = dist_utils.de_parallel(self.model).decoder
            start_ep = da.etjc_start_epoch
            if start_ep <= 0:
                start_ep = int(da.burn_epochs)
            da.etjc_module = ETJC(
                decoder.hidden_dim,
                decoder.num_classes,
                proto_dim=da.etjc_proto_dim,
                use_mlp=da.etjc_use_mlp,
                score_thr=da.etjc_score_thr,
                momentum=da.etjc_momentum,
                weight_es=da.etjc_weight_es,
                weight_ts=da.etjc_weight_ts,
                weight_cd=da.etjc_weight_cd,
                expert_proto_path=da.etjc_expert_proto_path,
                start_epoch=start_ep,
                ramp_epochs=da.etjc_ramp_epochs,
            ).to(self.device)
            # BaseSolver persists attributes with state_dict/load_state_dict.
            # Projection-free ETJC adds no optimizer group: burn optimizer
            # moments therefore remain compatible with the ETF baseline.
            self.etjc_module = da.etjc_module
            print(
                f'     ## ETJC v2 on: native_query_dim={da.etjc_module.proto_dim} '
                f'start_epoch={start_ep} ramp_epochs={da.etjc_ramp_epochs} '
                f'w_es/ts/cd={da.etjc_weight_es}/{da.etjc_weight_ts}/{da.etjc_weight_cd} ##')
        if da.eapa or da.efbc:
            from ..da.expert_alignment import ExpertAlignment
            if dist_utils.get_world_size() != 1:
                raise ValueError('SAT auxiliary heads currently require single-process training')
            decoder = dist_utils.de_parallel(self.model).decoder
            # Initialization must not shift the baseline augmentation/DN RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                da.sat_align_module = ExpertAlignment(
                    decoder.hidden_dim, decoder.num_classes, da.sat_cache_path,
                    eapa=da.eapa, efbc=da.efbc,
                    eapa_weight=da.eapa_weight, efbc_weight=da.efbc_weight,
                    temperature=da.sat_temperature, momentum=da.sat_momentum,
                    burn_epochs=da.burn_epochs, ramp_epochs=da.sat_ramp_epochs,
                ).to(self.device)
            self.sat_align_module = da.sat_align_module
            self._add_da_group(self.sat_align_module)
            self.optimizer.param_groups[-1]['sat_align'] = True
            print(f'     ## EAPA={da.eapa} EFBC={da.efbc} cache={da.sat_cache_path} ##')
        if da.self_anchoring:
            da.anchor = ShipAnchor(da.anchor_momentum, da.anchor_floor, da.anchor_sim)
        if da.prototype_align:
            decoder = dist_utils.de_parallel(self.model).decoder
            da.align = PrototypeAlign(
                decoder.hidden_dim, decoder.num_classes,
                da.das_weight, da.cpa_weight, da.proto_score,
                da.proto_memory, da.proto_memory_size,
                da.proto_conf_weight, da.contrast_temp,
            ).to(self.device)
            self._add_da_group(da.align)
        if da.visual_proto:
            decoder = dist_utils.de_parallel(self.model).decoder
            da.visual = VisualProtoAlign(
                decoder.hidden_dim, decoder.num_classes, da.clip_image_path,
                da.vpa_weight, da.vpa_score,
            ).to(self.device)
            self._add_da_group(da.visual)
        if da.sam_refine:
            da.sam = SamRefiner(
                checkpoint=da.sam_checkpoint,
                model_type=da.sam_model_type,
                expand=da.sam_expand,
                accept_tau=getattr(da, 'sam_accept_tau', 0.0),
                policy=da.sam_policy,
                guard=da.sam_guard,
                chunk_size=da.sam_chunk_size,
                proposal=da.sam_proposal,
                classwise=da.sam_classwise,
                device=self.device,
            )
            print(f'     ## {da.sam.extra_repr()} ##')
        if da.native_cue:
            from ..da.native_cue_quality import NativeCueQuality
            da.native_cue_module = NativeCueQuality.from_da(da).to(self.device).eval()
            print(
                f'     ## NativeCueQuality grid={da.native_cue_grid_size} '
                f'dilation={da.native_cue_dilation} reg={da.native_cue_reg} '
                f'cls={da.native_cue_cls} ##')
        if resume_path:
            print(f'Resume checkpoint from {resume_path}')
            self.load_resume_state(resume_path)
            # Stage-2 ablations resume `best_burn.pth`, whose last_epoch may be
            # earlier than burn_epochs-1 (best mid-burn). Skipping leftover burn
            # avoids re-training and overwriting that EMA with a worse score.
            # Mid-burn crash recovery via last.pth / checkpoint*.pth is unchanged.
            if da.burn_epochs > 0 and self.last_epoch < da.burn_epochs:
                resume_name = Path(resume_path).name
                if resume_name == 'best_burn.pth' or self.last_epoch == da.burn_epochs - 1:
                    self._stage2_external_burn_path = Path(resume_path)
                    if self.last_epoch != da.burn_epochs - 1:
                        print(
                            f'     ## Skip remaining burn '
                            f'(checkpoint epoch {self.last_epoch} → '
                            f'{da.burn_epochs - 1}); stage-2 will load '
                            f'{resume_path} ##'
                        )
                        self.last_epoch = da.burn_epochs - 1
        self._mark_backbone_groups()

        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            print("     ## Using Self-defined Scheduler-{} ## ".format(args.lrsheduler))
            in_stage2 = da.burn_epochs > 0 and self.last_epoch >= da.burn_epochs
            if in_stage2:
                self._resume_stage2_schedule(da, args)
            else:
                self.lr_scheduler = FlatCosineLRScheduler(self.optimizer, args.lr_gamma, iter_per_epoch, total_epochs=args.epoches, 
                                                    warmup_iter=args.warmup_iter, flat_epochs=args.flat_epoch, no_aug_epochs=args.no_aug_epoch)
            self.self_lr_scheduler = True
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        n_parameters = sum([p.numel() for p in self.model.parameters() if not p.requires_grad])
        print(f'number of non-trainable parameters: {n_parameters}')

        print(f'     ## DA switches: {da.summary()} ##')
        target_loader = None
        if da.mean_teacher or da.style_align:
            if self.ema is None:
                raise RuntimeError('mean_teacher requires use_ema: True')
            raw_target = args.build_dataloader('target_dataloader')
            self.target_dataloader = dist_utils.warp_loader(raw_target, shuffle=raw_target.shuffle)
            target_loader = CycleLoader(self.target_dataloader)
            # Resume-into-stage2 calibrates before target_loader exists; run now.
            if da.apr and da.burn_epochs > 0 and self.last_epoch >= da.burn_epochs:
                self._calibrate_apr_if_needed(da, args)

        top1 = 0
        best_stat = {'epoch': -1, }
        best_burn_ap50 = -1.0
        best_ap50 = -1.0
        save_best_ap50 = bool(getattr(args, 'save_best_ap50', False))
        # evaluate again before resume training
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            for k in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f'best_stat: {best_stat}')

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1
        for epoch in range(start_epoch, args.epoches):
            if (getattr(args, 'yaml_cfg', {}).get('da', {}).get('style_probe_burn_only', False)
                    and epoch >= da.burn_epochs):
                print('     ## DSR burn-only probe complete; stage-2 not started ##')
                break

            self.train_dataloader.set_epoch(epoch)
            if target_loader is not None and hasattr(self.target_dataloader, 'set_epoch'):
                self.target_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)
                if target_loader is not None and hasattr(self.target_dataloader, 'sampler'):
                    self.target_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                if dist_utils.is_dist_available_and_initialized():
                    torch.distributed.barrier()
                self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')

            if (
                da.burn_lr_drop_epoch > 0
                and epoch == da.burn_lr_drop_epoch
                and epoch < da.burn_epochs
            ):
                self._drop_burn_lr(da)

            if da.burn_epochs > 0 and epoch == da.burn_epochs:
                self._open_stage2(da, args)

            train_stats = train_one_epoch(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.model, 
                self.criterion, 
                self.train_dataloader, 
                self.optimizer, 
                self.device, 
                epoch, 
                max_norm=args.clip_max_norm, 
                print_freq=args.print_freq, 
                ema=self.ema, 
                scaler=self.scaler, 
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                da=da,
                target_loader=target_loader,
                postprocessor=self.postprocessor,
                output_dir=self.output_dir,
                style_diagnostic_interval=int(args.yaml_cfg.get('da', {}).get('style_diagnostic_interval', 0)),
            )

            if not self.self_lr_scheduler:  # update by epoch 
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                checkpoint_paths = [self.output_dir / 'last.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            eval_freq = max(1, int(getattr(args, 'eval_freq', 1) or 1))
            do_eval = ((epoch + 1) % eval_freq == 0) or (epoch == args.epoches - 1)
            test_stats = {}
            coco_evaluator = None
            if do_eval:
                module = self.ema.module if self.ema else self.model
                test_stats, coco_evaluator = evaluate(
                    module,
                    self.criterion,
                    self.postprocessor,
                    self.val_dataloader,
                    self.evaluator,
                    self.device
                )

                for k in test_stats:
                    if self.writer and dist_utils.is_main_process():
                        for i, v in enumerate(test_stats[k]):
                            self.writer.add_scalar(f'Test/{k}_{i}'.format(k), v, epoch)

                    if k in best_stat:
                        best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                        best_stat[k] = max(best_stat[k], test_stats[k][0])
                    else:
                        best_stat['epoch'] = epoch
                        best_stat[k] = test_stats[k][0]

                    in_burn = da.burn_epochs > 0 and epoch < da.burn_epochs
                    if in_burn and k == 'coco_eval_bbox' and len(test_stats[k]) > 1:
                        ap50 = test_stats[k][1]
                        if ap50 > best_burn_ap50 and self.output_dir:
                            best_burn_ap50 = ap50
                            self._save_stage1_best(da, epoch)
                            print(f'best_burn_ap50: {{\'epoch\': {epoch}, \'ap50\': {ap50}}}')

                    if (
                        save_best_ap50
                        and k == 'coco_eval_bbox'
                        and len(test_stats[k]) > 1
                        and self.output_dir
                    ):
                        ap50 = test_stats[k][1]
                        if ap50 > best_ap50:
                            best_ap50 = ap50
                            dist_utils.save_on_master(
                                self.state_dict(), self.output_dir / 'best_ap50.pth')
                            print(
                                f'best_ap50: {{\'epoch\': {epoch}, \'ap50\': {ap50}}}'
                            )

                    if best_stat[k] > top1:
                        best_stat_print['epoch'] = epoch
                        top1 = best_stat[k]
                        if self.output_dir and not in_burn:
                            if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                                dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                            else:
                                self._save_stage1_best(da, epoch)

                    best_stat_print[k] = max(best_stat[k], top1)
                    print(f'best_stat: {best_stat_print}')  # global best

                    if best_stat['epoch'] == epoch and self.output_dir and not in_burn:
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            if test_stats[k][0] > top1:
                                top1 = test_stats[k][0]
                                dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                        else:
                            top1 = max(test_stats[k][0], top1)
                            self._save_stage1_best(da, epoch)

                    elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        best_stat = {'epoch': -1, }
                        self.ema.decay -= 0.0001
                        self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                        print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')
            else:
                print(
                    f'     ## Skip val at epoch {epoch} '
                    f'(eval_freq={eval_freq}; next at '
                    f'{epoch + eval_freq - (epoch + 1) % eval_freq}) ##'
                )

            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))

    def _mark_backbone_groups(self):
        lowest = min(group['initial_lr'] for group in self.optimizer.param_groups)
        for group in self.optimizer.param_groups:
            group['is_backbone'] = group['initial_lr'] <= lowest * (1.0 + 1e-6)

    def _drop_burn_lr(self, da):
        """Cut the stage-1 learning rate. The student and the EMA teacher keep training."""
        if not self.self_lr_scheduler:
            return
        self.lr_scheduler.base_lrs = [value * da.burn_lr_gamma for value in self.lr_scheduler.base_lrs]
        self.lr_scheduler.min_lrs = [value * da.burn_lr_gamma for value in self.lr_scheduler.min_lrs]
        total, warmup, _, no_aug = self.lr_scheduler.lr_func.args
        flat = int(len(self.train_dataloader) * da.burn_epochs)
        self.lr_scheduler.lr_func = partial(flat_cosine_schedule, total, warmup, flat, no_aug)
        for group, base in zip(self.optimizer.param_groups, self.lr_scheduler.base_lrs):
            group['initial_lr'] = base
            group['lr'] = base
        print(
            f'     ## Stage 1 lr drop at epoch {da.burn_lr_drop_epoch}: '
            f'lr * {da.burn_lr_gamma}, EMA teacher keeps updating, '
            f'no pseudo labels through epoch {da.burn_epochs - 1} ##'
        )

    def _add_da_group(self, module):
        head = self.optimizer.param_groups[-1]
        self.optimizer.add_param_group({
            'params': [param for param in module.parameters() if param.requires_grad],
            'lr': head['lr'],
            'initial_lr': head['initial_lr'],
            'weight_decay': head.get('weight_decay', 0.0),
        })

    def _save_stage1_best(self, da, epoch):
        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')
        # Keep a burn-only snapshot. best_stg1 is also rewritten when stage-2
        # mAP improves, so RCS/pairing must not assume it is still the burn EMA.
        if da.burn_epochs > 0 and epoch < da.burn_epochs:
            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_burn.pth')
        if da.align is not None and epoch < da.burn_epochs:
            dist_utils.save_on_master(da.align.state_dict(), self.output_dir / 'best_align.pth')
        if da.visual is not None and epoch < da.burn_epochs:
            dist_utils.save_on_master(da.visual.state_dict(), self.output_dir / 'best_vpa.pth')

    def _calibrate_apr_if_needed(self, da, args):
        """Stage-2 APR: auto class×size thr + class keep-budget from unlabeled target."""
        if not da.apr:
            return
        out = Path(self.output_dir) / 'apr_calibrated.json'
        # Backward-compatible filename from AdaPL era.
        legacy = Path(self.output_dir) / 'adapl_thr_calibrated.json'
        from ..da.adapl_calibrate import (
            apply_calibration, calibrate_adapl, load_calibration, save_calibration,
        )
        load_path = out if out.exists() else (legacy if legacy.exists() else None)
        if load_path is not None:
            report = load_calibration(load_path)
            apply_calibration(da, report)
            print(
                f'     ## APR calib loaded: thr={da.apr_thr} '
                f'budget={da.apr_keep_budget} '
                f'lsr_on={getattr(da, "apr_lsr_on", True)} ##')
            return
        target_loader = getattr(self, 'target_dataloader', None)
        if target_loader is None:
            print('     ## APR calib skipped: no target_dataloader ##')
            return
        dataset = target_loader.dataset
        while hasattr(dataset, 'dataset'):
            dataset = dataset.dataset
        ids = list(getattr(dataset, 'ids', []))
        if not ids:
            print('     ## APR calib skipped: empty target ids ##')
            return
        n = min(int(da.apr_calibrate_n_images), len(ids))
        g = torch.Generator().manual_seed(int(getattr(args, 'seed', 0) or 0))
        perm = torch.randperm(len(ids), generator=g)[:n].tolist()
        img_folder = Path(dataset.img_folder)
        coco = dataset.coco

        class _Path:
            __slots__ = ('path', 'image_id')

            def __init__(self, path, image_id):
                self.path = path
                self.image_id = image_id

            def __fspath__(self):
                return str(self.path)

        paths = []
        for j in perm:
            image_id = ids[j]
            file_name = coco.loadImgs(image_id)[0]['file_name']
            paths.append(_Path(img_folder / file_name, image_id))

        from PIL import Image
        import numpy as np
        height, width = args.yaml_cfg.get('eval_spatial_size', [800, 800])

        def load_image(item):
            path = item.path if hasattr(item, 'path') else Path(item)
            with Image.open(path) as im:
                pixels = np.array(
                    im.convert('RGB').resize((width, height), Image.Resampling.BILINEAR),
                    copy=True)
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0
            return tensor, width, height

        teacher = self.ema.module if self.ema is not None else dist_utils.de_parallel(self.model)
        num_classes = int(args.yaml_cfg.get('num_classes', len(da.apr_thr)))
        print(f'     ## APR calibrating on {len(paths)} target images ##')
        report = calibrate_adapl(
            teacher, self.postprocessor, paths,
            da=da, num_classes=num_classes,
            expert_cache=da.expert_cache if da.etf else None,
            device=self.device,
            amp=bool(getattr(args, 'use_amp', False)),
            load_image=load_image,
        )
        apply_calibration(da, report)
        if dist_utils.is_main_process():
            save_calibration(out, report, extra=dict(
                seed=int(getattr(args, 'seed', 0) or 0),
                module='apr',
            ))
        print(
            f'     ## APR calib done: small_frac={report["small_frac"]:.3f} '
            f'dens={report["dens"]:.2f} thr={da.apr_thr} '
            f'lsr_on={report.get("lsr_on")} delta_s={report.get("delta_s")} '
            f'budget={da.apr_keep_budget} '
            f'qwp_gamma={da.apr_qwp_gamma} '
            f'has_expert={report.get("has_expert")} ##')

    def _resume_stage2_schedule(self, da, args):
        """Keep the resumed student and teacher. Only rebuild the stage-2 schedule.

        The align head is not stored in last.pth. Restore the weights loaded when
        stage 2 opened, and drop its Adam state so the moments match those weights.
        """
        align_path = self.output_dir / 'best_align.pth'
        if da.align is not None and align_path.exists():
            da.align.load_state_dict(torch.load(align_path, map_location='cpu'))
            da.align.to(self.device)
            align_ids = {id(param) for param in da.align.parameters()}
            for param in [param for param in self.optimizer.state if id(param) in align_ids]:
                del self.optimizer.state[param]
        vpa_path = self.output_dir / 'best_vpa.pth'
        if da.visual is not None and vpa_path.exists():
            da.visual.load_state_dict(torch.load(vpa_path, map_location='cpu'))
            da.visual.to(self.device)
        self.lr_scheduler = FlatCosineLRScheduler(
            self.optimizer, args.lr_gamma, len(self.train_dataloader),
            total_epochs=da.stage2_epochs, warmup_iter=da.stage2_warmup_iter,
            flat_epochs=da.stage2_flat_epoch, no_aug_epochs=da.stage2_no_aug_epoch)
        da.lr_epoch_offset = da.burn_epochs
        print(
            f'     ## Resume stage 2 from epoch {self.last_epoch + 1}: '
            f'kept the checkpoint weights, stage2_lr={da.stage2_lr}, '
            f'backbone_lr={da.stage2_backbone_lr} ##'
        )
        self._calibrate_apr_if_needed(da, args)

    def _open_stage2(self, da, args):
        """Load the burn-in EMA into the student and the teacher, then drop the learning rate.

        Optimizer state and last_epoch stay as they are. load_resume_state would
        rewind both. Prefer an explicit resume burn path (ablation from another
        run's best_burn) over a local best_burn that may have been written by
        leftover burn epochs. Otherwise prefer local best_burn so stage-2
        rewrites of best_stg1 cannot reopen on a mid-MT snapshot.
        """
        burn_path = self.output_dir / 'best_burn.pth'
        external = getattr(self, '_stage2_external_burn_path', None)
        if external is not None:
            path = external
        elif burn_path.exists():
            path = burn_path
        else:
            path = self.output_dir / 'best_stg1.pth'
        state = torch.load(path, map_location='cpu')
        weights = state['ema']['module']
        dist_utils.de_parallel(self.model).load_state_dict(weights)
        self.ema.load_state_dict(state['ema'])
        align_path = self.output_dir / 'best_align.pth'
        if da.align is not None:
            da.align.load_state_dict(torch.load(align_path, map_location='cpu'))
            da.align.to(self.device)
        vpa_path = self.output_dir / 'best_vpa.pth'
        if da.visual is not None and vpa_path.exists():
            da.visual.load_state_dict(torch.load(vpa_path, map_location='cpu'))
            da.visual.to(self.device)
        for group in self.optimizer.param_groups:
            new_lr = da.stage2_backbone_lr if group.get('is_backbone') else da.stage2_lr
            group['lr'] = new_lr
            group['initial_lr'] = new_lr
        self.lr_scheduler = FlatCosineLRScheduler(
            self.optimizer, args.lr_gamma, len(self.train_dataloader),
            total_epochs=da.stage2_epochs, warmup_iter=da.stage2_warmup_iter,
            flat_epochs=da.stage2_flat_epoch, no_aug_epochs=da.stage2_no_aug_epoch)
        da.lr_epoch_offset = da.burn_epochs
        print(
            f'     ## Stage 2 at epoch {da.burn_epochs}: '
            f'loaded burn-in EMA from {path.name} '
            f'(checkpoint epoch {state.get("last_epoch")}, best AP50), '
            f'lr={da.stage2_lr}, backbone_lr={da.stage2_backbone_lr} ##'
        )
        self._calibrate_apr_if_needed(da, args)

    def val(self, ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)

        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return
