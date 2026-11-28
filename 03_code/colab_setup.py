# Setup run by the first cell of every notebook (exec'd in the notebook's namespace).
# The notebook cell only finds this file and runs it, so fixes here reach every notebook
# without editing the notebooks. Expects ACD_ROOT, NOTEBOOK_CODE, IN_COLAB, SETUP_FILE from the cell.
import glob, hashlib, json, os, subprocess, sys
from pathlib import Path

root = Path(SETUP_FILE).resolve().parents[1]
if root != Path(ACD_ROOT).resolve() or not (root / "09_pairwise_correction/protocol/study2.json").is_file():
    raise RuntimeError("Setup must be loaded from the selected working copy.")

# 1b. Sync conflict copies such as "train (1).py" or "pairs (1).csv": Google Drive keeps both versions
# when the PC and the cloud copy changed while syncing was paused. Stop before they mix with the real files.
import re   # noqa: E402
_dups = [p.relative_to(root) for sub in ('03_code', '02_data', '01_protocol') if (root / sub).is_dir()
         for p in (root / sub).rglob('*') if p.is_file() and re.search(r' \(\d+\)(\.[^/]*)?$', p.name)]
if _dups:
    print('Duplicate copies made by a Google Drive sync conflict:', *_dups[:20], sep='\n  ')
    raise RuntimeError('Google Drive made duplicate copies, named like "file (1).py". On the PC, move every '
                       'file with "(1)" in its name into the folder _old_sync_copies (keep the file without '
                       '"(1)"), wait until Drive says "Up to date", then run again. RUN_GUIDE_AR.md, part 1b.')

# 2. Can Colab write into it?
_probe = root / '04_outputs' / '.write_check'
try:
    _probe.parent.mkdir(exist_ok=True)
    _probe.write_text('ok')
    _ok = _probe.read_text() == 'ok'
    _probe.unlink()
except OSError as e:
    _ok = False
    print(e)
if not _ok:
    raise PermissionError('Colab cannot write into the project folder. Use the alternative in RUN_GUIDE_AR.md '
                          '(move the folder into My Drive), then run again.')


# 3. Same version of notebook, code and data? (catches an old Colab tab or an unfinished Drive sync)
def _code_version(code):   # same as acd.runs.code_fingerprint()
    h = hashlib.sha256()
    for f in sorted((code / 'acd').glob('*.py')) + sorted((code / 'configs').rglob('*.yaml')):
        h.update(f.name.encode())
        h.update(f.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


CODE_VERSION = _code_version(root / '03_code')
if CODE_VERSION != NOTEBOOK_CODE:
    raise RuntimeError(f'This notebook ({NOTEBOOK_CODE}) and the code in the folder ({CODE_VERSION}) are different '
                       'versions: Drive has not finished syncing, or this tab is an old copy. Check that Google Drive '
                       'for desktop on the PC says "up to date", then Runtime > Disconnect and delete runtime, close '
                       'this tab, open the notebook again from Drive and Run all. If it persists, tell Claude.')
if not globals().get('ACD_PREPARE_DATA', False):
    _manifest = root / '02_data/manifests/pairs_sha256.json'
    _pairs = root / '02_data/processed/pairs.csv'
    if not _manifest.is_file() or not _pairs.is_file():
        raise FileNotFoundError('Run notebook 01_prepare_data before this notebook.')
    _want = json.loads(_manifest.read_text())['pairs.csv']
    if hashlib.sha256(_pairs.read_bytes()).hexdigest() != _want:
        raise RuntimeError('pairs.csv differs from its manifest. Recheck dataset preparation.')


# 4. Libraries: install only what is missing; pip's notes about unrelated Colab packages are hidden
def _pins(req):
    out = {}
    for line in req.read_text().splitlines():
        line = line.split('#')[0].strip()
        if '==' in line:
            name, ver = line.split('==')
            out[name.strip()] = ver.strip()
    return out


def _installed(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


if IN_COLAB:
    _req = root / '03_code' / 'requirements.txt'
    _need = {n: v for n, v in _pins(_req).items() if _installed(n) != v}
    if _need:
        if any(n in sys.modules for n in _need):
            raise RuntimeError('An older library is already loaded in this session. Runtime > Restart session, then Run all.')
        print('installing', ', '.join(f'{n}=={v}' for n, v in _need.items()), '...')
        _r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(_req)],
                            capture_output=True, text=True)
        if _r.returncode != 0:
            print(_r.stdout[-3000:], _r.stderr[-3000:])
            raise RuntimeError('pip install failed (output above)')
        print('installed. (pip notes about other Colab packages, such as gradio or diffusers, are hidden: '
              'this project does not use them.)')
    _bad = {n: _installed(n) for n, v in _pins(_req).items() if _installed(n) != v}
    if _bad:
        raise RuntimeError(f'wrong library versions after install: {_bad}')

from acd import paths, checkpoint   # noqa: E402

print('project root :', paths.ROOT)
print('outputs go to:', paths.OUTPUTS)
print('checkpoints  :', checkpoint.ckpt_dir())
print('code version :', CODE_VERSION, '(notebook and folder match; data checked)')
