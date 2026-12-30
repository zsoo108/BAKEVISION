"""Windows one-click launcher; stdlib only, no package install or DB override."""
import argparse
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import uuid
import webbrowser
import threading
import hashlib
import traceback

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT.parent / '.venv' / 'Scripts' / 'python.exe'
RUNTIME = ROOT / '.runtime' / 'bakevision'
PROJECT_ID = hashlib.sha256(str(ROOT).replace('\\','/').lower().encode()).hexdigest()
REQUIRED_ROUTES = {'/api/health', '/api/products', '/api/detect', '/api/orders',
                   '/api/analytics/sales-history', '/api/forecast/demo',
                   '/api/dev/detection-comparison/status'}


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    # A concurrent Windows reader can briefly block replacement of its open file.
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


@contextmanager
def startup_lock():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    name = 'Local\\BAKEVISION-start-' + hashlib.sha256(str(ROOT).lower().encode()).hexdigest()[:24]
    handle = kernel.CreateMutexW(None, True, name)
    if not handle:
        raise RuntimeError('실행 중복 방지 잠금을 만들 수 없습니다.')
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(handle)
        raise RuntimeError('다른 BAKEVISION 실행 파일이 서버를 준비 중입니다. 준비 완료 후 다시 실행하세요.')
    try:
        yield
    finally:
        kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def listening(port):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=.3):
            return True
    except OSError:
        return False


def get(port, path):
    # Local readiness must not go through the OpenAI/system HTTP proxy.
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        conn.request('GET', path)
        response = conn.getresponse()
        body = response.read(2 * 1024 * 1024)
        if response.status != 200:
            raise ValueError(f'HTTP {response.status} on {port}{path}')
        return body
    finally:
        conn.close()


def backend_ready(port):
    try:
        health = json.loads(get(port, '/api/health'))
        schema = json.loads(get(port, '/openapi.json'))
        return (isinstance(health,dict) and isinstance(schema,dict) and isinstance(schema.get('info'),dict)
                and isinstance(schema.get('paths'),dict) and health.get('status')=='ok'
                and schema['info'].get('title')=='AI Bakery POS' and REQUIRED_ROUTES<=schema['paths'].keys())
    except (OSError, ValueError, http.client.HTTPException):
        return False


def frontend_ready(port):
    try:
        html = get(port, '/').decode('utf-8')
        module = get(port, '/src/App.jsx').decode('utf-8')
        identity=json.loads(get(port,'/__bakevision_launcher.json'))
        return isinstance(identity,dict) and identity.get('application')=='BAKEVISION Vite' and identity.get('project')==PROJECT_ID and 'BAKEVISION' in html and '/@vite/client' in html and 'POSWorkspace' in module and 'DetectionCompare' in module
    except (OSError, ValueError, http.client.HTTPException):
        return False


def proxy_ready(frontend_port, backend_port):
    try:
        identity=json.loads(get(frontend_port,'/__bakevision_launcher.json'))
        return (isinstance(identity,dict) and identity.get('api_target')==f'http://127.0.0.1:{backend_port}'
                and json.loads(get(frontend_port, '/api/health')) == json.loads(get(backend_port, '/api/health'))
                and json.loads(get(frontend_port, '/api/products')) == json.loads(get(backend_port, '/api/products')))
    except (OSError, ValueError, http.client.HTTPException):
        return False


def wait_ready(probe, port, child=None, status_file=None, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if probe(port):
            return
        if status_file and status_file.exists():
            state = json.loads(status_file.read_text(encoding='utf-8'))
            if state.get('status') in ('exited', 'failed'):
                raise RuntimeError(f"서버가 준비 전에 종료됐습니다. {state.get('role')} 창 또는 {status_file.parent} 로그를 확인하세요.")
        if child and child.poll() is not None:
            raise RuntimeError(f'서버 실행 창이 종료됐습니다. 로그: {status_file.parent}')
        time.sleep(.3)
    raise RuntimeError(f'{port}번 서버 준비 시간이 초과됐습니다. 실행 창의 오류를 확인하세요.')


def serve(args):
    role = args.serve
    state_file = Path(args.state_file)
    cwd = ROOT if role == 'backend' else ROOT / 'frontend'
    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    if role == 'backend':
        command = [str(PYTHON), '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', str(args.backend_port)]
    else:
        # Exactly the local Vite entrypoint used by `npm run dev`, without .cmd
        # quoting problems in Korean/space-containing paths. No npm install.
        command = [shutil.which('node'), str(ROOT / 'frontend/node_modules/vite/bin/vite.js'),
                   '--host', '127.0.0.1', '--port', str(args.frontend_port), '--strictPort']
        env['BAKEVISION_BACKEND_URL'] = f'http://127.0.0.1:{args.backend_port}'
    state = dict(role=role, wrapper_pid=os.getpid(), status='starting', run_id=args.run_id)
    code = 1
    try:
        ctypes.windll.kernel32.SetConsoleTitleW(f'BAKEVISION - {role} ({args.backend_port if role == "backend" else args.frontend_port})')
        print(f'BAKEVISION {role} · 종료: Ctrl+C. 이 창을 닫아도 서버가 종료됩니다.', flush=True)
        stop_file=state_file.with_suffix('.stop')
        if role == 'backend':
            # Run the existing Uvicorn app in this venv process. This also avoids
            # orphaning a real Python process behind a Windows venv redirector.
            os.chdir(ROOT)
            sys.path.insert(0,str(ROOT))
            import uvicorn
            server=uvicorn.Server(uvicorn.Config('backend.main:app',host='127.0.0.1',port=args.backend_port))
            def watch_stop():
                while not stop_file.exists() and not server.should_exit:
                    time.sleep(.2)
                if stop_file.exists():server.should_exit=True
            threading.Thread(target=watch_stop,daemon=True).start()
            state.update(status='running',server_pid=os.getpid())
            write_json(state_file,state)
            server.run()
            code=0 if server.started else 1
        else:
            child = subprocess.Popen(command, cwd=cwd, env=env)
            state.update(status='running', server_pid=child.pid)
            write_json(state_file, state)
            while child.poll() is None:
                if stop_file.exists():
                    child.terminate()
                    break
                time.sleep(.2)
            code=child.wait(timeout=8)
            if stop_file.exists():code=0
        state.update(status='exited',exit_code=code)
    except KeyboardInterrupt:
        if 'child' in locals() and child.poll() is None:
            child.terminate()
            child.wait(timeout=8)
        state.update(status='exited', exit_code=0)
        code=0
    except Exception:
        state.update(status='failed', exit_code=1)
        traceback.print_exc()
    finally:
        write_json(state_file, state)
    if not args.headless and not state_file.with_suffix('.stop').exists():
        try:
            input(f'서버 종료 (코드 {code}). 오류 메시지를 확인한 후 Enter로 창을 닫으세요. ')
        except (EOFError, KeyboardInterrupt):
            pass
    return code


def lifecycle(folder, message):
    with (folder / 'launcher.log').open('a', encoding='utf-8') as log:
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    print(message, flush=True)


def stop_owned(args, reason):
    for _, state_file in args._owned.values():
        state_file.with_suffix('.stop').write_text(reason, encoding='utf-8')
    deadline = time.monotonic() + 15
    while any(child.poll() is None for child, _ in args._owned.values()) and time.monotonic() < deadline:
        time.sleep(.2)
    if args._owned:
        codes = ', '.join(f'{role}={child.poll()}' for role, (child, _) in args._owned.items())
        lifecycle(args._log_folder, f'[종료 상태] {codes}')


def monitor(args, folder):
    failures = 0
    while True:
        for role, (child, state_file) in args._owned.items():
            code = child.poll()
            state = json.loads(state_file.read_text(encoding='utf-8'))
            if code is not None or state.get('status') in ('exited', 'failed'):
                raise RuntimeError(f'{role} 서버 종료 (코드 {state.get("exit_code", code)}). 로그: {folder / (role + ".log")}')
        try:
            for port in (args.backend_port, args.frontend_port):
                if json.loads(get(port, '/api/health')).get('status') != 'ok':
                    raise ValueError(f'{port} health 응답이 정상이 아닙니다.')
            failures = 0
        except (OSError, ValueError, AttributeError, http.client.HTTPException) as error:
            failures += 1
            lifecycle(folder, f'[상태 확인 실패 {failures}/3] {error}')
            if failures == 3:
                raise RuntimeError(f'서버 또는 Vite 프록시 상태 확인이 3회 연속 실패했습니다. 로그: {folder}') from None
        time.sleep(3)


def launch(args):
    args._owned = {}
    if os.name != 'nt':
        raise RuntimeError('이 실행 파일은 Windows용입니다.')
    if not PYTHON.is_file():
        raise RuntimeError(f'기존 Python 가상환경을 찾을 수 없습니다: {PYTHON}')
    if not (ROOT / 'models' / 'best.pt').is_file():
        raise RuntimeError('기존 models/best.pt를 찾을 수 없습니다. 모델을 복원한 후 다시 실행하세요.')
    if not shutil.which('node') or not (ROOT / 'frontend/node_modules/vite/bin/vite.js').is_file():
        raise RuntimeError('Node.js 또는 frontend/node_modules의 기존 Vite가 없습니다. 설치 상태를 확인하세요.')
    with startup_lock():
        roles = [('backend', args.backend_port, backend_ready), ('frontend', args.frontend_port, frontend_ready)]
        reuse = {}
        # Validate both occupied ports before launching either new server.
        for role, port, probe in roles:
            reuse[role] = listening(port)
            if reuse[role]:
                try:
                    wait_ready(probe, port, timeout=6)
                except RuntimeError:
                    raise RuntimeError(f'{port}번 포트를 다른 프로그램 또는 호환되지 않는 서버가 사용 중입니다. 해당 창에서 확인/종료 후 다시 실행하세요. 자동 종료하거나 다른 포트로 이동하지 않습니다.') from None
        run_id = uuid.uuid4().hex
        folder = RUNTIME / run_id
        folder.mkdir(parents=True, exist_ok=True)
        args._log_folder = folder
        result = dict(run_id=run_id, url=f'http://127.0.0.1:{args.frontend_port}/', started=[], reused=[], browser_opened=False)
        for role, port, probe in roles:
            if reuse[role]:
                print(f'[재사용] BAKEVISION {role}: {port}', flush=True)
                result['reused'].append(role)
                continue
            print(f'[시작] BAKEVISION {role}: {port} · 준비 상태 확인 중…', flush=True)
            if role == 'backend':
                configured = Path(os.getenv('BAKERY_DB_PATH') or ROOT / 'backend/storage/bakery.sqlite3')
                effective = configured if configured.is_absolute() else ROOT / configured
                print(f'[DB 설정 유지] {effective.resolve()}', flush=True)
            state_file = folder / f'{role}.json'
            command = [str(PYTHON), str(Path(__file__).resolve()), '--serve', role, '--state-file', str(state_file),
                       '--run-id', run_id, '--backend-port', str(args.backend_port), '--frontend-port', str(args.frontend_port)]
            command.append('--headless')
            with (folder / f'{role}.log').open('w', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW,
                                         stdout=log, stderr=subprocess.STDOUT)
            args._owned[role] = (child, state_file)
            wait_ready(probe, port, child, state_file)
            # Windows venv python.exe may be a redirector spawning the actual
            # Python process. Record both PIDs rather than conflating them.
            state = json.loads(state_file.read_text(encoding='utf-8'))
            result['started'].append(dict(role=role, spawn_pid=child.pid,
                                          wrapper_pid=state['wrapper_pid'], state_file=str(state_file)))
        # A running Vite page is insufficient: validate its actual /api proxy too.
        wait_ready(lambda port: proxy_ready(port, args.backend_port), args.frontend_port, timeout=15)
        lifecycle(folder, f'[준비 완료] {result["url"]} · FastAPI {args.backend_port} · 로그: {folder}')
        if not args.no_browser:
            result['browser_opened'] = bool(webbrowser.open(result['url'], new=0))
            if not result['browser_opened']:
                lifecycle(folder, '[안내] 브라우저를 직접 열어 위 주소로 접속하세요.')
        write_json(folder / 'result.json', result)
        write_json(RUNTIME / 'last_launch.json', result)
    # Release the startup mutex before monitoring. A second double-click must
    # still be able to reuse the running servers.
    if args.monitor:
        lifecycle(folder, '이 창을 열어 두세요. Ctrl+C는 이 실행에서 시작한 서버만 종료합니다.')
        monitor(args, folder)
    return 0


def main():
    parser = argparse.ArgumentParser(description='BAKEVISION Windows launcher')
    parser.add_argument('--backend-port', type=int, default=8000)
    parser.add_argument('--frontend-port', type=int, default=5174)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--headless', action='store_true', help='Skip the worker exit prompt')
    parser.add_argument('--monitor', action='store_true', help='Keep the launch console open; Ctrl+C stops owned servers')
    parser.add_argument('--serve', choices=['backend', 'frontend'])
    parser.add_argument('--state-file')
    parser.add_argument('--run-id')
    args = parser.parse_args()
    if not (1 <= args.backend_port <= 65535 and 1 <= args.frontend_port <= 65535) or args.backend_port == args.frontend_port:
        parser.error('Backend/frontend ports must be distinct integers between 1 and 65535.')
    if args.serve:
        return serve(args)
    try:
        return launch(args)
    except KeyboardInterrupt:
        if hasattr(args, '_log_folder'):
            lifecycle(args._log_folder, '[종료 요청] Ctrl+C')
            stop_owned(args, 'operator requested stop')
        return 0
    except Exception as error:
        if hasattr(args, '_log_folder'):
            lifecycle(args._log_folder, f'[실행 중단] {error}')
            stop_owned(args, 'launcher failed')
        else:
            print(f'[실행 중단] {error}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
