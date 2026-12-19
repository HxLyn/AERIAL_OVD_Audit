from pathlib import Path
from transformers import AutoTokenizer
import json
A=Path(__file__).resolve().parent
b=AutoTokenizer.from_pretrained('../LAE-DINO/weights/bert-base-uncased',local_files_only=True)
info={}
for f in sorted((A/'cfg').glob('*.json')):
 m=json.loads(f.read_text());words=m['text'];assert not any(('(' in w or '_' in w) for w in words)
 prompt=''.join(w+'. ' for w in words);ids=b(prompt)['input_ids'];assert len(ids)<=256 and b.unk_token_id not in ids
 info[f.stem]=dict(prompt=prompt,labels=m['ids'],n_tokens=len(ids),ids=ids,tokens=b.convert_ids_to_tokens(ids));print(f.stem,len(ids))
assert len(info)==26
(A/'tokens.json').write_text(json.dumps(info,indent=2))
