"""User-authorized GPU reservation with no background compute.

The driver-only server keeps a small sentinel allocation during benchmarks and
holds 20 GiB while idle. Release/hold are synchronous; a dead benchmark owner
causes automatic reacquisition. The Unix socket is private to the current user.
"""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess

DEFAULT_SOCKET = f'/tmp/nano-moe-gpu0-lease-{os.getuid()}.sock'


def request(path, action, owner_pid=None):
    payload = dict(action=action, owner_pid=os.getpid() if owner_pid is None else owner_pid)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(20)
        client.connect(str(path))
        client.sendall(json.dumps(payload).encode()+b'\n')
        data = bytearray()
        while not data.endswith(b'\n'):
            chunk = client.recv(65536)
            if not chunk:
                raise RuntimeError('GPU reservation server closed its response')
            data.extend(chunk)
    result = json.loads(data)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def process_identity(pid):
    try:
        path = Path(f'/proc/{int(pid)}')
        if path.stat().st_uid != os.getuid():
            return None
        fields = (path/'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        return fields[19]
    except (OSError, ValueError):
        return None


def other_gpu_processes(uuid):
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    return [int(pid.strip()) for line in output.splitlines()
            for device, pid in [line.split(',')]
            if device.strip() == uuid and int(pid.strip()) != os.getpid()]


class DriverReservation:
    def __init__(self, device, expected_uuid, idle_gib):
        self.lib = C.CDLL('libcuda.so.1')
        specs = {
            'cuInit': [C.c_uint], 'cuDeviceGet': [C.POINTER(C.c_int), C.c_int],
            'cuDeviceGetUuid': [C.c_void_p, C.c_int],
            'cuCtxCreate_v2': [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
            'cuCtxDestroy_v2': [C.c_void_p], 'cuCtxSynchronize': [],
            'cuMemAlloc_v2': [C.POINTER(C.c_uint64), C.c_size_t],
            'cuMemFree_v2': [C.c_uint64],
            'cuMemGetInfo_v2': [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
            'cuGetErrorString': [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, args in specs.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, C.c_int
        self.call('cuInit', 0)
        dev = C.c_int()
        self.call('cuDeviceGet', C.byref(dev), device)
        raw = (C.c_ubyte * 16)()
        self.call('cuDeviceGetUuid', C.byref(raw), dev)
        import uuid
        self.uuid = 'GPU-' + str(uuid.UUID(bytes=bytes(raw)))
        if self.uuid != expected_uuid:
            raise RuntimeError(f'Wrong GPU: expected {expected_uuid}, got {self.uuid}')
        self.context = C.c_void_p()
        self.call('cuCtxCreate_v2', C.byref(self.context), 4, dev)
        self.sentinel = C.c_uint64()
        self.call('cuMemAlloc_v2', C.byref(self.sentinel), 65536)
        self.idle = C.c_uint64()
        self.idle_bytes = 0
        self.target = int(idle_gib * (1 << 30))

    def call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            msg = C.c_char_p()
            self.lib.cuGetErrorString(result, C.byref(msg))
            raise RuntimeError(f'{name}: CUDA {result}: {msg.value!r}')

    def hold(self):
        if self.idle_bytes:
            return
        free, total = C.c_size_t(), C.c_size_t()
        self.call('cuMemGetInfo_v2', C.byref(free), C.byref(total))
        size = min(self.target, max(0, free.value - (1 << 30)))
        if size:
            self.call('cuMemAlloc_v2', C.byref(self.idle), size)
        self.idle_bytes = size

    def release(self):
        if self.idle_bytes:
            self.call('cuMemFree_v2', self.idle)
            self.idle = C.c_uint64()
            self.idle_bytes = 0
        self.call('cuCtxSynchronize')

    def close(self):
        self.call('cuCtxDestroy_v2', self.context)


def serve(args):
    path = Path(args.socket)
    if path.exists():
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError(f'Refusing to replace non-owned socket: {path}')
        try:
            existing = request(path, 'status')
        except (OSError, RuntimeError):
            path.unlink()
        else:
            raise RuntimeError(f'GPU reservation already running: {existing}')
    reservation = DriverReservation(args.gpu, args.uuid, args.idle_gib)
    owner = None
    owner_identity = None
    running = True

    def stop_signal(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(4)
        server.settimeout(2)
        try:
            reservation.hold()
            print(json.dumps(dict(event='started', pid=os.getpid(), uuid=reservation.uuid,
                                  idle_bytes=reservation.idle_bytes)), flush=True)
            while running:
                if owner is not None and process_identity(owner) != owner_identity:
                    # A killed runner can leave an orphaned benchmark. Do not
                    # consume its allocation headroom before that child exits.
                    if not other_gpu_processes(reservation.uuid):
                        owner = owner_identity = None
                        reservation.hold()
                        print(json.dumps(dict(event='owner_exited_reacquire', idle_bytes=reservation.idle_bytes)), flush=True)
                try:
                    connection, _ = server.accept()
                except socket.timeout:
                    continue
                with connection:
                    connection.settimeout(10)
                    data = bytearray()
                    while not data.endswith(b'\n') and len(data) < 4096:
                        chunk = connection.recv(4096)
                        if not chunk:
                            break
                        data.extend(chunk)
                    try:
                        payload = json.loads(data)
                        action = payload['action']
                        caller = int(payload.get('owner_pid', 0))
                        if action in {'release', 'hold'} and owner is not None and caller != owner:
                            raise RuntimeError(f'Reservation is owned by active benchmark PID {owner}')
                        if action == 'release':
                            identity = process_identity(caller)
                            if identity is None:
                                raise RuntimeError('release requires a live owner process of the same user')
                            reservation.release()
                            owner, owner_identity = caller, identity
                        elif action == 'hold':
                            owner = owner_identity = None
                            reservation.hold()
                        elif action == 'stop':
                            running = False
                        elif action != 'status':
                            raise ValueError(f'Unknown action: {action}')
                        response = dict(pid=os.getpid(), uuid=reservation.uuid, owner_pid=owner,
                                        idle_bytes=reservation.idle_bytes, sentinel_bytes=65536)
                    except Exception as error:
                        response = dict(error=str(error))
                    connection.sendall(json.dumps(response).encode()+b'\n')
        finally:
            reservation.close()
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve', 'status', 'release', 'hold', 'stop'])
    parser.add_argument('--socket', default=DEFAULT_SOCKET)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--uuid', default='GPU-6723430a-7b5a-911c-4872-82dbccf61781')
    parser.add_argument('--idle-gib', type=float, default=20)
    args = parser.parse_args()
    if args.action == 'serve':
        serve(args)
    else:
        print(json.dumps(request(args.socket, args.action), indent=2))


if __name__ == '__main__':
    main()
