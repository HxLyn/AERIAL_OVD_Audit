from pathlib import Path as P
s=P('padded_v2/recheck.py').read_text(encoding='utf-8-sig').replace("p=root/'verified'","p=root").replace("original=root.parent.parent/'candidate_ota/verified'","original=root.parent/'_r13_ota_20261218_v1'")
P('server_recheck.py').write_text(s,encoding='utf8')

