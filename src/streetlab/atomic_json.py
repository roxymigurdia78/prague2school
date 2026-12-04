"""Replace JSON atomically, allowing brief Windows reader/antivirus locks."""
import json
from pathlib import Path
import time
import uuid


def save_json(path,value,*,allow_nan=True,newline=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=allow_nan,indent=2)+
                             ('\n' if newline else ''),encoding='utf-8')
        delays=(0,.01,.03,.08,.16)
        for index,delay in enumerate(delays):
            if delay:time.sleep(delay)
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if index==len(delays)-1:raise
    finally:
        try:temporary.unlink(missing_ok=True)
        except OSError:pass
