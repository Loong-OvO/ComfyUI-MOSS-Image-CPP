"""Single-flight MossInfer protocol 2 client. No HTTP or shell execution."""
import atexit
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time


def executable():
    name = 'moss-server.exe' if os.name == 'nt' else 'moss-server'
    override = os.getenv('MOSS_SERVER_PATH')
    if override:
        path = Path(override).expanduser()
        if path.is_absolute() and path.is_file():
            return path
        raise FileNotFoundError('Set MOSS_SERVER_PATH to the absolute moss-server executable')
    here = Path(__file__).resolve().parent
    for candidate in [here / 'bin' / name, *sorted((here.parents[2] / 'native' / 'mossimage.cpp').glob('mossinfer-*/bin/' + name), reverse=True)]:
        if candidate.is_file():
            return candidate
    path = shutil.which(name)
    if path and Path(path).is_absolute():
        return Path(path)
    raise FileNotFoundError('Install MossInfer 2.4.0 and set MOSS_SERVER_PATH (see README)')


def _reader(pipe, messages):
    try:
        for line in pipe:
            messages.put(json.loads(line))
    except Exception as exc:
        messages.put({'error': {'message': str(exc)}})
    finally:
        messages.put(None)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = self.timer = self.config = None
        self.seq = 0

    def _close(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        p, self.proc, self.config = self.proc, None, None
        if not p:
            return
        try:
            if p.poll() is None:
                try:
                    p.stdin.write(b'{"id":0,"method":"shutdown"}\n')
                    p.stdin.flush()
                except OSError:
                    pass
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
        finally:
            p.stdin.close()
            p.stdout.close()

    def close(self):
        with self.lock:
            self._close()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._close()

    def _request(self, method, params, tick, timeout):
        self.seq += 1
        data = json.dumps(dict(id=self.seq, method=method, params=params),
                          ensure_ascii=False, allow_nan=False).encode('utf-8')
        if len(data) >= 1048576:
            raise ValueError('MossInfer request exceeds 1 MiB')
        self.proc.stdin.write(data + b'\n')
        self.proc.stdin.flush()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            tick(None)
            try:
                m = self.messages.get(timeout=.2)
            except queue.Empty:
                continue
            if m is None:
                raise RuntimeError(f'moss-server exited ({self.proc.poll()}); check ComfyUI logs')
            if 'error' in m:
                raise RuntimeError(f'{method}: {m["error"]}')
            if m.get('id') != self.seq:
                continue
            event = m.get('event')
            if event == 'progress':
                tick(m.get('fraction'))
            elif event == 'done':
                if m.get('status') != 'ok':
                    raise RuntimeError(str(m.get('message') or m.get('error') or m)[:1600])
                return m
            elif not event and method != 'generate':
                return m['result']
        raise TimeoutError('MossInfer timed out: ' + method)

    def generate(self, config, params, seconds, tick):
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            warm = bool(self.proc and self.proc.poll() is None and self.config == config)
            try:
                if not warm:
                    self._close()
                    self.messages = queue.Queue()
                    self.proc = subprocess.Popen([str(executable())], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    threading.Thread(target=_reader, args=(self.proc.stdout, self.messages), daemon=True).start()
                    hello = self._request('hello', {}, tick, 30)
                    if hello.get('protocol_version') != 2:
                        raise RuntimeError('MossInfer protocol 2 required')
                    self._request('load', config, tick, 180)
                    self.config = config
                result = self._request('generate', params, tick, 1800)
            except BaseException:
                self._close()
                raise
            if seconds:
                self.timer = threading.Timer(seconds, self._expire)
                self.timer.daemon = True
                self.timer.start()
            else:
                self._close()
            return result, warm


ENGINE = Engine()
atexit.register(ENGINE.close)
