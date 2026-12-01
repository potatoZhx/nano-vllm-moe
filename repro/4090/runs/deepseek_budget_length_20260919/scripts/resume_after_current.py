"""Resume the corrected MoE-SpAc probe after the current serial runner releases its lock."""
import fcntl,subprocess,time
from common import *
while True:
    with (ROOT/'runner.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:break
    time.sleep(60)
with (ROOT/'resume.log').open('a') as f:
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
