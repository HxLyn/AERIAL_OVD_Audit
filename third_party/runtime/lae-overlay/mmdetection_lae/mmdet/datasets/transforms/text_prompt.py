"""Training-time text prompt augmentation for LAE-1M.

The transform keeps the class order and the original class-name anchor, but
with probability ``p`` attaches an equivalent short prompt to each class:

    {"plane": {"prefix": "a "}, "ship": {"name": "vessel"}}

``PackDetInputs`` must include ``caption_prompt`` in ``meta_keys``; the
detector's existing ``to_enhance_text_prompts`` then builds the caption and
the class-token positive map.

``p=None`` reads ``LAE_PROMPT_AUG_P`` from the environment (default 0.0), so
adding this transform to the shared LAE-1M pipeline is a no-op unless the
experiment opts in.
"""

import os
import random
from typing import Dict, Optional

from mmdet.registry import TRANSFORMS


_DEFAULT_SYNONYMS = {
    'plane': 'airplane',
    'ship': 'vessel',
    'storage tank': 'oil tank',
    'baseball diamond': 'baseball field',
    'ground track field': 'track and field',
    'harbor': 'harbour',
    'large vehicle': 'large vehicles',
    'small vehicle': 'small vehicles',
    'roundabout': 'traffic circle',
    'soccer ball field': 'soccer field',
    'container crane': 'crane',
}


@TRANSFORMS.register_module()
class RandomTextPrompt:
    """Randomly rewrite class captions with equivalent short prompts."""

    def __init__(self,
                 p: Optional[float] = None,
                 max_classes: int = 50,
                 max_chars: int = 700,
                 synonyms: Optional[Dict[str, str]] = None,
                 prefixes=('a ', 'the '),
                 suffixes=(' in a satellite image',
                           ' in an aerial image',
                           ' from above')) -> None:
        if p is None:
            p = float(os.environ.get('LAE_PROMPT_AUG_P', '0.0'))
        self.p = float(p)
        self.max_classes = int(max_classes)
        self.max_chars = int(max_chars)
        self.synonyms = dict(_DEFAULT_SYNONYMS)
        if synonyms:
            self.synonyms.update(synonyms)
        self.prefixes = tuple(prefixes)
        self.suffixes = tuple(suffixes)
        if not 0.0 <= self.p <= 1.0:
            raise ValueError('RandomTextPrompt.p must be in [0, 1]')

    @staticmethod
    def _estimate(prompt, classes) -> int:
        total = 0
        for name in classes:
            item = prompt.get(name, {})
            total += len(item.get('prefix', '')) + len(
                item.get('name', name)) + len(item.get('suffix', ''))
            total += len(' . ')
        return total

    def _classes(self, text):
        if isinstance(text, str):
            return [part.strip() for part in text.split('.') if part.strip()]
        return [str(part) for part in text]

    def __call__(self, results):
        # The anchor path is exactly the original prompt pipeline.
        results['caption_prompt'] = None
        if self.p <= 0.0:
            return results
        text = results.get('text')
        if text is None:
            return results
        classes = self._classes(text)
        if not classes or len(classes) > self.max_classes:
            return results
        if random.random() >= self.p:
            return results

        mode = random.choice(('prefix', 'suffix', 'synonym', 'prefix_suffix'))
        prompt = {}
        for name in classes:
            item = {}
            if mode in ('prefix', 'prefix_suffix'):
                item['prefix'] = random.choice(self.prefixes)
            if mode in ('suffix', 'prefix_suffix'):
                item['suffix'] = random.choice(self.suffixes)
            if mode in ('synonym', 'prefix_suffix'):
                synonym = self.synonyms.get(name)
                if synonym:
                    item['name'] = synonym
            prompt[name] = item
        # Keep the caption under the 256-token text budget.  Drop the suffix
        # first, then the prefix; if the plain class list is already too long,
        # fall back to the anchor.
        if self._estimate(prompt, classes) > self.max_chars:
            for item in prompt.values():
                item.pop('suffix', None)
        if self._estimate(prompt, classes) > self.max_chars:
            for item in prompt.values():
                item.pop('prefix', None)
        if self._estimate(prompt, classes) > self.max_chars:
            prompt = None
        results['caption_prompt'] = prompt
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(p={self.p}, '
                f'max_classes={self.max_classes})')
