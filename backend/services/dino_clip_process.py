"""Keep photo inference in its own Windows Python environment."""
import base64
import json
import os
import subprocess
import threading
from pathlib import Path

from backend.database.store import DomainError

ROOT = Path(__file__).resolve().parents[2]


class DinoClipProcess:
    def __init__(self):
        self.process = None
        self.lock = threading.Lock()

    def _start(self):
        python = ROOT.parent / '.venv_dino_clip' / 'Scripts' / 'python.exe'
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        env['HF_HUB_OFFLINE'] = '1'
        # Limit contention with the POS on small CPUs. Respect explicit thread settings.
        if 'OMP_NUM_THREADS' not in env and 'MKL_NUM_THREADS' not in env and 4 <= (os.cpu_count() or 0) <= 8:
            env['OMP_NUM_THREADS'] = '3'
        env.setdefault('BAKERY_DINO_CHECKPOINT', str(ROOT / 'models/dino-clip/dino'))
        env.setdefault('BAKERY_CLIP_CHECKPOINT', str(ROOT / 'models/dino-clip/clip'))
        self.process = subprocess.Popen(
            [str(python), '-B', '-u', '-m', 'backend.services.dino_clip_worker'],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )

    def analyze(self, content, products, *, trial=False, camera=False):
        if not self.lock.acquire(blocking=False):
            raise DomainError(429, 'dino_clip_busy', '이전 사진을 분석 중입니다. 잠시 후 다시 시도하세요.')
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self._start()
            request = {'image': base64.b64encode(content).decode('ascii'), 'products': products, 'trial': trial}
            if camera:
                request['camera'] = True
            self.process.stdin.write(json.dumps(request).encode('ascii') + b'\n')
            self.process.stdin.flush()
            response = json.loads(self.process.stdout.readline())
        except (OSError, ValueError):
            self.close()
            raise DomainError(503, 'dino_clip_unavailable', '분리된 사진 분석 환경을 시작할 수 없습니다.') from None
        finally:
            self.lock.release()
        if 'error' in response:
            error = response['error']
            raise DomainError(error['status'], error['code'], error['message'])
        return response['result']

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            process.stdout.close()
