# SUP-AF: set the supervision-validity mask & IASP (B1) anchor configuration.
# QTCD (2026-12-09, Commit 2A): mount offline priors + qtcd_* configuration and
# inject 'homography_matrix' into every PackDetInputs in the training pipeline.
import os
import re
import torch
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper

from mmdet.registry import HOOKS

QTCD_MODES = ('none', 'qtcd', 'ignore_region',
              'pseudo_label_calib', 'pseudo_label_raw')


def _norm_name(s):
    """Normalise a class name for cross-vocabulary matching."""
    s = str(s).lower().replace('-', ' ').replace('_', ' ')
    return re.sub(r'\s+', ' ', s).strip()


@HOOKS.register_module()
class SupafSetupHook(Hook):

    priority = 'VERY_HIGH'

    def __init__(self,
                 ignore_classes=None,
                 mask_mode='class',
                 random_seed=0,
                 vocab_filter=None,
                 scope_ids_file=None,
                 txt_anchor_weight=0.0,
                 geo_anchor_weight=0.0,
                 xmodal_sp_weight=0.0,
                 xmodal_sp_rate=0.0,
                 xmodal_prefixes=('text_feat_map', 'encoder.text_layers',
                                  'encoder.fusion_layers'),
                 # ---------------- QTCD (Commit 2A) ----------------
                 qtcd_mode='none',
                 qtcd_prior_cache=None,
                 qtcd_known_scope=False,
                 qtcd_rho_bg=1.0,
                 qtcd_lambda_box=0.50,
                 qtcd_lambda_floor=0.25,
                 qtcd_gt_iou_thr=0.45,
                 qtcd_dup_iou_thr=0.50,
                 qtcd_contain_iof=0.70,
                 qtcd_contain_area_ratio=4.0,
                 qtcd_hi_phi=0.65,
                 qtcd_match_iou=0.30,
                 qtcd_pseudo_thr=0.40,
                 qtcd_enable_mod1=True,
                 qtcd_enable_calib=True,
                 qtcd_enable_mod3=True,
                 qtcd_cal_floor_tau=0.0,
                 qtcd_mod3_1to1=False,
                 anchor_ckpt=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.ignore_classes = list(ignore_classes) if ignore_classes else None
        assert mask_mode in ('class', 'random', 'off', 'absent')
        self.mask_mode = mask_mode
        self.random_seed = int(random_seed)
        self.vocab_filter = list(vocab_filter) if vocab_filter else None
        self.scope_ids = None
        if scope_ids_file:
            import json as _json
            with open(scope_ids_file) as _f:
                self.scope_ids = set(int(x) for x in _json.load(_f)['ids'])
        self.txt_anchor_weight = float(txt_anchor_weight)
        self.geo_anchor_weight = float(geo_anchor_weight)
        self.xmodal_sp_weight = float(xmodal_sp_weight)
        self.xmodal_sp_rate = float(xmodal_sp_rate)
        self.xmodal_prefixes = tuple(xmodal_prefixes) if xmodal_prefixes else ()
        self.anchor_ckpt = anchor_ckpt

        # ---------------- QTCD ----------------
        assert qtcd_mode in QTCD_MODES, qtcd_mode
        self.qtcd_mode = qtcd_mode
        self.qtcd_prior_cache = qtcd_prior_cache
        self.qtcd_known_scope = bool(qtcd_known_scope)
        self.qtcd_rho_bg = float(qtcd_rho_bg)
        self.qtcd_lambda_box = float(qtcd_lambda_box)
        self.qtcd_lambda_floor = float(qtcd_lambda_floor)
        self.qtcd_gt_iou_thr = float(qtcd_gt_iou_thr)
        self.qtcd_dup_iou_thr = float(qtcd_dup_iou_thr)
        self.qtcd_contain_iof = float(qtcd_contain_iof)
        self.qtcd_contain_area_ratio = float(qtcd_contain_area_ratio)
        self.qtcd_hi_phi = float(qtcd_hi_phi)
        self.qtcd_match_iou = float(qtcd_match_iou)
        self.qtcd_pseudo_thr = float(qtcd_pseudo_thr)
        self.qtcd_enable_mod1 = bool(qtcd_enable_mod1)
        self.qtcd_enable_calib = bool(qtcd_enable_calib)
        self.qtcd_enable_mod3 = bool(qtcd_enable_mod3)
        self.qtcd_cal_floor_tau = float(qtcd_cal_floor_tau)
        self.qtcd_mod3_1to1 = bool(qtcd_mod3_1to1)

    # ------------------------------------------------------------------ #
    def _model(self, runner):
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        return model

    def _head(self, runner):
        return getattr(self._model(runner), 'bbox_head', None)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _train_class_names(runner):
        """Read the training vocabulary order from the config (DIOR20 order)."""
        try:
            ds = runner.cfg['train_dataloader']['dataset']
            if isinstance(ds, (list, tuple)):
                ds = ds[0]
            if 'datasets' in ds:
                ds = ds['datasets'][0]
            names = ds['metainfo']['classes']
            return [str(n) for n in names]
        except Exception:
            return None

    @staticmethod
    def _inject_homography_meta(dataset):
        """Recursively add 'homography_matrix' to every PackDetInputs."""
        from mmdet.datasets.transforms import PackDetInputs
        n = 0
        seen = set()

        def walk(obj, depth=0):
            nonlocal n
            if depth > 12 or obj is None:
                return
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, PackDetInputs):
                mk = list(getattr(obj, 'meta_keys', None) or [])
                if 'homography_matrix' not in mk:
                    obj.meta_keys = tuple(mk + ['homography_matrix'])
                n += 1
                return
            if isinstance(obj, (list, tuple)):
                for o in obj:
                    walk(o, depth + 1)
                return
            for attr in ('datasets', 'dataset', 'pipeline',
                         'transforms', 'transform'):
                sub = getattr(obj, attr, None)
                if sub is not None and sub is not obj:
                    walk(sub, depth + 1)

        walk(dataset)
        return n

    def _mount_qtcd(self, runner, model, head):
        """Load the offline prior cache and remap its class ids to the training
        vocabulary order. NEVER use cache labels directly: the cache stores
        channel indices of its own category order (DIOR20), while older caches
        shipped an alphabetically sorted `classes` tuple."""
        if self.qtcd_mode == 'none':
            head.qtcd_mode = 'none'
            head.qtcd_cal_floor_tau = 0.0
            head.qtcd_mod3_1to1 = False
            return
        cache_path = self.qtcd_prior_cache
        if not cache_path or not os.path.exists(cache_path):
            raise RuntimeError('[QTCD] prior cache not found: %r' % (cache_path,))
        cache = torch.load(cache_path, map_location='cpu')

        # cache-side channel order: explicit class_order if present, else the
        # (possibly alphabetical) classes tuple -- both are resolved by NAME.
        cache_order = list(cache.get('class_order', cache['classes']))
        m_c = cache['m_c']
        if isinstance(m_c, torch.Tensor):
            m_c_src = [float(x) for x in m_c]
        else:
            m_c_src = [float(m_c[n]) for n in cache_order]

        train_classes = self._train_class_names(runner)
        if not train_classes:
            raise RuntimeError('[QTCD] cannot read training class names')
        norm_cache = [_norm_name(n) for n in cache_order]
        norm_train = [_norm_name(n) for n in train_classes]

        cache2train = {}
        unmapped = []
        for ci, cn in enumerate(norm_cache):
            if cn in norm_train:
                cache2train[ci] = norm_train.index(cn)
            else:
                unmapped.append(cache_order[ci])
        if len(cache2train) != len(cache_order):
            raise RuntimeError('[QTCD] unmapped classes: %r' % (unmapped,))

        lut = torch.full((len(cache_order),), -1, dtype=torch.long)
        for ci, ti in cache2train.items():
            lut[ci] = ti
        if int(lut.min()) < 0:
            raise RuntimeError('[QTCD] label LUT has unmapped entries')

        n_bad = 0
        n_tot = 0
        for _img, d in cache['priors'].items():
            lab = d['labels'].long()
            n_tot += lab.numel()
            newlab = lut[lab]
            n_bad += int((newlab < 0).sum())
            d['labels'] = newlab.to(torch.int16)
        if n_bad:
            raise RuntimeError('[QTCD] %d/%d labels failed remap' % (n_bad, n_tot))

        # per-training-class m_c vector
        m_c_train = torch.tensor(
            [m_c_src[norm_cache.index(n)] for n in norm_train],
            dtype=torch.float32)

        model._qtcd_prior_cache = cache
        head._qtcd_prior_cache = cache
        head._qtcd_m_c = m_c_train
        head._qtcd_class_order = tuple(train_classes)
        head.qtcd_mode = self.qtcd_mode
        # Known-Scope needs the hidden-class names; keep them here because
        # head.supaf_ignore_classes is deliberately cleared under QTCD.
        head.qtcd_ignore_classes = (list(self.ignore_classes)
                                    if self.ignore_classes else None)
        head.qtcd_known_scope = self.qtcd_known_scope
        head.qtcd_rho_bg = self.qtcd_rho_bg
        head.qtcd_lambda_box = self.qtcd_lambda_box
        head.qtcd_lambda_floor = self.qtcd_lambda_floor
        head.qtcd_gt_iou_thr = self.qtcd_gt_iou_thr
        head.qtcd_dup_iou_thr = self.qtcd_dup_iou_thr
        head.qtcd_contain_iof = self.qtcd_contain_iof
        head.qtcd_contain_area_ratio = self.qtcd_contain_area_ratio
        head.qtcd_hi_phi = self.qtcd_hi_phi
        head.qtcd_match_iou = self.qtcd_match_iou
        head.qtcd_pseudo_thr = self.qtcd_pseudo_thr
        head.qtcd_enable_mod1 = self.qtcd_enable_mod1
        head.qtcd_enable_calib = self.qtcd_enable_calib
        head.qtcd_enable_mod3 = self.qtcd_enable_mod3
        head.qtcd_cal_floor_tau = self.qtcd_cal_floor_tau
        head.qtcd_mod3_1to1 = self.qtcd_mod3_1to1
        print('[QTCD] v2 opts: cal_floor_tau=%.4f mod3_1to1=%s'
              % (self.qtcd_cal_floor_tau, self.qtcd_mod3_1to1), flush=True)

        rows = []
        for ci, cname in enumerate(cache_order):
            ti = cache2train[ci]
            rows.append('%2d->%2d %s' % (ci, ti, train_classes[ti]))
        runner.logger.info('[QTCD] mode=%s known_scope=%s rho_bg=%.2f '
                           'lambda_box=%.2f lambda_floor=%.2f'
                           % (self.qtcd_mode, self.qtcd_known_scope,
                              self.qtcd_rho_bg, self.qtcd_lambda_box,
                              self.qtcd_lambda_floor))
        runner.logger.info('[QTCD] cache=%s imgs=%d' % (cache_path,
                                                        len(cache['priors'])))
        runner.logger.info('[QTCD] class map (cache_idx -> train_idx name):')
        for i in range(0, len(rows), 5):
            runner.logger.info('[QTCD]   ' + ' | '.join(rows[i:i + 5]))
        runner.logger.info('[QTCD] m_c(train order)=%s'
                           % ['%.3f' % float(x) for x in m_c_train])

    # ------------------------------------------------------------------ #
    def before_train(self, runner):
        model = self._model(runner)
        head = getattr(model, 'bbox_head', None)
        if head is None:
            return
        if self.mask_mode == 'off' or not self.ignore_classes:
            head.supaf_ignore_classes = None
        else:
            head.supaf_ignore_classes = list(self.ignore_classes)
        head.supaf_vocab_filter = self.vocab_filter
        head.supaf_scope_ids = self.scope_ids
        head.supaf_mask_mode = self.mask_mode
        head.supaf_random_seed = self.random_seed
        head.supaf_debug = True

        model._supaf_txt_anchor_weight = self.txt_anchor_weight
        model._supaf_geo_anchor_weight = self.geo_anchor_weight
        model._supaf_xmodal_sp_weight = self.xmodal_sp_weight
        model._supaf_init_tfm_w = None
        model._supaf_init_tfm_b = None
        model._supaf_init_xmodal = None

        need_tfm = (self.txt_anchor_weight > 0 or self.geo_anchor_weight > 0) and getattr(model, 'text_feat_map', None) is not None
        need_xm = (self.xmodal_sp_weight > 0 or self.xmodal_sp_rate > 0) and bool(self.xmodal_prefixes)
        is_resume = bool(getattr(runner, '_resume', False))
        init_ckpt = self.anchor_ckpt or (runner.cfg.get('load_from', None) if hasattr(runner, 'cfg') else None)
        init_sd = None
        anchor_src = 'model'
        if (is_resume or self.anchor_ckpt) and (need_tfm or need_xm) and init_ckpt and os.path.exists(init_ckpt):
            _raw = torch.load(init_ckpt, map_location='cpu')
            _sd = _raw.get('state_dict', _raw) if isinstance(_raw, dict) else {}
            init_sd = {(k[7:] if k.startswith('module.') else k): v for k, v in _sd.items()}
            anchor_src = init_ckpt

        if need_tfm:
            if init_sd is not None and 'text_feat_map.weight' in init_sd:
                model._supaf_init_tfm_w = init_sd['text_feat_map.weight'].detach().clone().to(
                    device=model.text_feat_map.weight.device, dtype=model.text_feat_map.weight.dtype)
                if model.text_feat_map.bias is not None and 'text_feat_map.bias' in init_sd:
                    model._supaf_init_tfm_b = init_sd['text_feat_map.bias'].detach().clone().to(
                        device=model.text_feat_map.bias.device, dtype=model.text_feat_map.bias.dtype)
            else:
                model._supaf_init_tfm_w = model.text_feat_map.weight.detach().clone()
                if model.text_feat_map.bias is not None:
                    model._supaf_init_tfm_b = model.text_feat_map.bias.detach().clone()

        if need_xm:
            init_xm = {}
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if any(name == p or name.startswith(p + '.') for p in self.xmodal_prefixes):
                    if init_sd is not None and name in init_sd and init_sd[name].shape == param.shape:
                        init_xm[name] = init_sd[name].detach().clone().to(device=param.device, dtype=param.dtype)
                    else:
                        init_xm[name] = param.detach().clone()
            model._supaf_init_xmodal = init_xm
        if is_resume and (need_tfm or need_xm):
            runner.logger.info('[SUPAF] Resume anchor source: %s (tfm=%s, xmodal=%d)' % (
                anchor_src, model._supaf_init_tfm_w is not None,
                0 if not model._supaf_init_xmodal else len(model._supaf_init_xmodal)))

        # ---- QTCD: priors + homography meta (Commit 2A) ----
        self._mount_qtcd(runner, model, head)
        if self.qtcd_mode != 'none':
            # the legacy [B,1,T] mask must stay inert under QTCD
            head.supaf_ignore_classes = None

        try:
            n_pack = self._inject_homography_meta(runner.train_dataloader.dataset)
            runner.logger.info('[QTCD] homography_matrix injected into %d '
                               'PackDetInputs' % n_pack)
        except Exception as _e:
            if self.qtcd_mode != 'none':
                raise RuntimeError(
                    '[QTCD] homography injection failed: %r' % (_e,))
            n_pack = -1
            runner.logger.info('[QTCD] homography injection failed: %r' % (_e,))
        if self.qtcd_mode != 'none' and n_pack == 0:
            raise RuntimeError(
                '[QTCD] no PackDetInputs patched, refusing to train blind. '
                'Add \'homography_matrix\' to PackDetInputs.meta_keys in the '
                'config as a second line of defence.')

        runner.logger.info(
            '[SUPAF] ignore_classes=%s mode=%s seed=%d vocab_filter=%s '
            'scope_ids=%s | IASP(B1) txt=%.3g geo=%.3g xmodal_sp_rate=%.3g (n_tensors=%d)'
            % (head.supaf_ignore_classes, self.mask_mode, self.random_seed,
               head.supaf_vocab_filter,
               'none' if self.scope_ids is None else len(self.scope_ids),
               self.txt_anchor_weight, self.geo_anchor_weight,
               self.xmodal_sp_rate,
               0 if not model._supaf_init_xmodal else len(model._supaf_init_xmodal)))

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if self.xmodal_sp_rate <= 0:
            return
        accum = getattr(runner.optim_wrapper, '_accumulative_counts', 1)
        if (batch_idx + 1) % max(int(accum), 1) != 0:
            return
        model = self._model(runner)
        init_xm = getattr(model, '_supaf_init_xmodal', None)
        if not init_xm:
            return
        # Decoupled L2-SP (init-anchored weight decay): DDP-safe, zero autograd conflict
        lr = float(runner.optim_wrapper.optimizer.param_groups[0]['lr'])
        pull = min(lr * self.xmodal_sp_rate, 0.05)
        if pull <= 0:
            return
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in init_xm:
                    p0 = init_xm[name].to(device=param.device, dtype=param.dtype)
                    param.data.add_(p0 - param.data, alpha=pull)

    def after_train_epoch(self, runner):
        head = self._head(runner)
        if head is not None:
            runner.logger.info('[SUPAF] epoch done, mask stayed %s'
                               % getattr(head, 'supaf_mask_mode', None))

