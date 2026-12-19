"""SUP-AF P0 dump hook v2 — controlled single-step acceptance.

Fixes over v1:
  * resets Python/NumPy/Torch CPU+GPU RNG right before the first forward, so the
    DN sampler and any stochastic branch start from a known state regardless of
    what the dataloader workers consumed;
  * caches the actual batch to disk on the first run and replays it afterwards,
    so both sides see literally the same input;
  * stores gradient VECTORS (not norms) so the comparison can report
    max|g1-g2| and ||g1-g2||2 / max(||g1||2, ||g2||2);
  * optionally applies the text-vocabulary filter (SUPAF_VOCAB_FILTER) so the
    same hook serves the "20-class+mask vs 15-class filtered" comparison.

Two comparisons this hook is used for, kept separate:
  (a) patched vs pristine, filter OFF  -> same input, same RNG, same weights.
  (b) filter ON vs filter OFF          -> class identity + token semantics.
      positive_map column indices are EXPECTED to shift in (b).
"""
import hashlib
import json
import os
import pickle
import random

import numpy as np
import torch
from mmengine.hooks import Hook

from mmdet.registry import HOOKS

WATCH = ('bbox_head', 'language_model', 'backbone', 'dn_query_generator')
SEED = int(os.environ.get('SUPAF_P0_SEED', '20261118'))
CACHE = os.environ.get('SUPAF_P0_BATCH', '/tmp/p0_batch.pkl')


@HOOKS.register_module()
class SupafP0DumpHook(Hook):

    priority = 'LOW'

    def __init__(self, out=None, cache_batch=True, **kwargs):
        super().__init__(**kwargs)
        self.out = out or os.environ.get('SUPAF_P0_OUT', '/tmp/p0.json')
        self.cache_batch = cache_batch
        self._armed = False
        self.dn_in = []
        self.emb = None
        self.grads = {}
        self.caption = None

    # ---------------------------------------------------------------- setup
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if batch_idx != 0 or self._armed:
            return
        self._armed = True

        model = getattr(runner.model, 'module', runner.model)

        # (1) replay a cached batch, else store this one
        if self.cache_batch and os.path.exists(CACHE):
            with open(CACHE, 'rb') as f:
                cached = pickle.load(f)
            for k, v in cached.items():
                if k in data_batch:
                    data_batch[k] = v
        elif self.cache_batch:
            with open(CACHE, 'wb') as f:
                pickle.dump({k: v for k, v in data_batch.items()}, f)

        # (2) RNG reset immediately before the forward
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        # (3) vocabulary filter, if requested
        filt = os.environ.get('SUPAF_VOCAB_FILTER')
        model.bbox_head.supaf_vocab_filter = (
            [x for x in filt.split(',') if x] if filt else None)

        # (4) capture positive_maps: DetDataPreprocessor may hand the model a
        # different sample object, so read them right after loss() returns.
        self._pm = []
        _orig_loss = model.loss
        def _loss_wrap(inputs, data_samples):
            out = _orig_loss(inputs, data_samples)
            self._pm = [getattr(d.gt_instances, 'positive_maps', None)
                        for d in data_samples]
            return out
        model.loss = _loss_wrap

        # (5) probes
        emb = model.dn_query_generator.label_embedding

        def emb_fwd(mod, inp, out):
            self.dn_in.append(inp[0].detach().cpu())
            self.emb = out.detach().cpu()

        emb.register_forward_hook(emb_fwd)

        self._embw = emb.weight.detach().float().cpu()

        lm = getattr(model, 'language_model', None)
        if lm is not None:
            def lm_pre(mod, inp):
                self.caption = list(inp[0])[0] if inp and inp[0] else None
            lm.register_forward_pre_hook(lm_pre)

        for pre in WATCH:
            mod = getattr(model, pre, None)
            if mod is None:
                continue
            for pname, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                key = '%s.%s' % (pre, pname)
                p.register_hook(self._mk(key))

    def _mk(self, key):
        def hook(g):
            self.grads[key] = g.detach().float().cpu().clone()
        return hook

    # ---------------------------------------------------------------- dump
    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if batch_idx != 0:
            return
        samples = data_batch['data_samples']
        model_self = getattr(runner.model, 'module', runner.model)
        gts = samples[0].gt_instances
        pm_cols = []
        for si, pm in enumerate(self._pm or []):
            if pm is None:
                pm_cols.append(None)
                continue
            pm_cols.append([torch.nonzero(pm[i]).flatten().tolist()
                            for i in range(len(pm))])
        w = self._embw
        rec = dict(
            loss={k: repr(float(v)) for k, v in (outputs or {}).items()
                  if torch.is_tensor(v)},
            labels=[int(x) for x in gts.labels],
            labels_all=[[int(x) for x in s.gt_instances.labels] for s in samples],
            pm_cols=pm_cols,
            caption=self.caption,
            filter=os.environ.get('SUPAF_VOCAB_FILTER') or None,
            dn_labels=[t.flatten().tolist()[:24] for t in self.dn_in],
            emb_md5=(hashlib.md5(
                self.emb.flatten().numpy().tobytes()).hexdigest()
                if self.emb is not None else None),
            row_md5=[hashlib.md5(w[i].detach().numpy().tobytes()).hexdigest()[:10]
                     for i in range(w.shape[0])],
            gkeys=sorted(self.grads),
        )
        # per-image mask statistics: how many text columns are zeroed in each
        # sample's row, and the offending column indices (from the class maps,
        # never a hard-coded count).
        tok = getattr(model_self, 'bbox_head', None)
        _tok = getattr(tok, '_supaf_ignore_tokens', None) if tok is not None else None
        if _tok is not None:
            rec['mask_zero_per_sample'] = [int((r == 0).sum()) for r in _tok]
            rec['mask_cols_per_sample'] = [[int(x) for x in
                                            torch.nonzero(r == 0).flatten().tolist()[:12]]
                                           for r in _tok]
            rec['img_ids'] = [int(s.metainfo.get('img_id', -1))
                              for s in samples]
        else:
            rec['mask_zero_per_sample'] = None
        with open(self.out, 'w') as f:
            json.dump(rec, f, indent=2, sort_keys=True)
        torch.save({k: self.grads[k] for k in rec['gkeys']},
                   self.out.replace('.json', '.pt'))
        runner.logger.info('[P0] dumped %s (+ .pt)' % self.out)
