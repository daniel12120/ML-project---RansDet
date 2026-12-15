"""Process containment: find the process that is encrypting the watched folder and suspend it."""
import os
import time
from pathlib import Path

try:
    import psutil  # only needed for --contain
except ImportError:
    psutil = None

from src.agent.utils import ActionLog

# Processes that are never suspended (lowercase)
PROTECTED_NAMES = {
    'system', 'system idle process', 'idle', 'registry', 'memory compression', 'secure system',
    'smss.exe', 'csrss.exe', 'wininit.exe', 'winlogon.exe', 'services.exe', 'lsass.exe',
    'lsaiso.exe', 'svchost.exe', 'dwm.exe', 'explorer.exe', 'fontdrvhost.exe', 'sihost.exe',
    'msmpeng.exe', 'nissrv.exe', 'searchindexer.exe', 'taskmgr.exe', 'conhost.exe',
    'init', 'systemd', 'launchd', 'kernel_task', 'sshd', 'loginwindow', 'windowserver',
}
SYSTEM_USERS = ('nt authority\\', 'root')
MONITOR_CMDLINE_MARKERS = ('monitor.py', 'agent.monitor')   # never suspend the monitor itself


def _write_counts() -> dict:
    """Return pid -> (process, bytes it has written so far) for every readable process."""
    out = {}
    for proc in psutil.process_iter():
        try:
            out[proc.pid] = (proc, proc.io_counters().write_bytes)
        except (psutil.Error, OSError, AttributeError):
            pass
    return out


def _name(proc) -> str:
    """Return the process name, or '?' if it already ended."""
    try:
        return proc.name()
    except Exception:
        return '?'


def is_protected(proc, own_pids) -> bool:
    """Decide whether a process must never be suspended.

    Args:
        proc: a psutil.Process.
        own_pids: pids of this program, its parents and its children.
    Returns:
        True for system processes, our own tree, the monitor, or when we cannot be sure.
        Suspending the wrong process (e.g. explorer.exe) would be worse than the attack.
    """
    if proc.pid in own_pids or proc.pid <= 4:
        return True
    try:
        if (proc.name() or '').lower() in PROTECTED_NAMES:
            return True
        if (proc.username() or '').lower().startswith(SYSTEM_USERS):
            return True
        windir = os.environ.get('SystemRoot', '').lower()    # empty on non-Windows systems
        if windir and (proc.exe() or '').lower().startswith(windir + os.sep):
            return True
        if any(m in arg.lower() for arg in proc.cmdline() for m in MONITOR_CMDLINE_MARKERS):
            return True
    except Exception:
        return True                                # cannot be sure => do not touch it
    return False


class Containment:
    """Finds and suspends the process that holds files of the watched folder open."""

    def __init__(self, root: Path, data_dir: Path, act: ActionLog):
        """Remember the folders.

        Args:
            root: the watched folder.
            data_dir: the monitor's own data folder (its open files are never evidence).
            act: action logger.
        """
        self.root = root
        self.data_dir = data_dir
        self.act = act

    def open_watched_files(self, proc) -> set:
        """Return the files inside the watched folder (not our own data) that proc holds open."""
        root = str(self.root).lower() + os.sep
        data = str(self.data_dir).lower() + os.sep
        try:
            paths = [f.path for f in proc.open_files()]
        except (psutil.Error, OSError):
            return set()
        return {p for p in paths if p.lower().startswith(root) and not p.lower().startswith(data)}

    def find_writers(self, rounds=10, interval=0.5):
        """Look for the process that is writing into the watched folder.

        Args:
            rounds: how many times to sample the write counters.
            interval: seconds between samples.
        Returns:
            (hits, writers): hits = pid -> (process, open files in the watched folder), the
            only evidence for a suspend; writers = pid -> (process, bytes written meanwhile),
            only shown as a hint.
        Note:
            open_files() on every process is very slow on Windows, so only processes that
            are writing right now are checked.
        """
        me = psutil.Process()
        own_pids = {me.pid}
        own_pids |= {p.pid for p in me.parents()}
        own_pids |= {p.pid for p in me.children(recursive=True)}
        hits, writers = {}, {}
        before = _write_counts()
        for _ in range(rounds):
            time.sleep(interval)
            now = _write_counts()
            for pid, (proc, total) in now.items():
                if pid in own_pids or pid not in before or total <= before[pid][1]:
                    continue
                written = total - before[pid][1] + (writers[pid][1] if pid in writers else 0)
                writers[pid] = (proc, written)
                paths = self.open_watched_files(proc)
                if paths and not is_protected(proc, own_pids):
                    hits[pid] = (proc, paths)
            if hits:
                break
            before = now
        return hits, writers

    def _report_not_identified(self, names, writers):
        """Tell the user that no process could be pinned down (nothing is suspended)."""
        top = sorted(writers.items(), key=lambda kv: -kv[1][1])[:3]
        hint = ', '.join('%s(pid %d, %d B)' % (_name(p), pid, b) for pid, (p, b) in top) or 'none'
        print("  [CONTAIN] writer process could not be identified reliably "
              "(no process holds files under the watched folder). Nothing suspended.\n"
              "            active writers (not proof): %s\n" % hint)
        self.act('CONTAIN', names, 'NOT_IDENTIFIED', 'active writers: ' + hint)

    def _suspend(self, names, pid, proc, paths):
        """Suspend one process and report it (the user can resume it with the printed command)."""
        try:
            name, exe = proc.name(), proc.exe()
            proc.suspend()
            print("  [CONTAINED] SUSPENDED PID %d  %s\n               path: %s\n"
                  "               open files: %s\n"
                  "               resume: python -c "
                  "\"import psutil; psutil.Process(%d).resume()\"\n"
                  % (pid, name, exe, '; '.join(sorted(paths)[:3]), pid))
            self.act('CONTAIN', names, 'SUSPENDED',
                     'pid=%d name=%s exe=%s open=%s' % (pid, name, exe, ';'.join(sorted(paths))))
        except psutil.Error as e:
            print("  [CONTAIN FAILED] PID %d: %s\n" % (pid, e))
            self.act('CONTAIN', names, 'FAILED', 'pid=%d %s' % (pid, e))

    def contain(self, files):
        """React to a burst alert: suspend the process holding the affected files.

        Args:
            files: relative paths of the files in the burst (only used for the log).
        Note:
            Runs in its own thread because sampling takes several seconds and the monitor
            must keep classifying meanwhile.
        """
        names = ';'.join(files)
        if psutil is None:
            print("  [CONTAIN] psutil not installed (pip install psutil)\n")
            self.act('CONTAIN', names, 'FAILED', 'psutil not installed')
            return
        hits, writers = self.find_writers()
        if not hits:
            self._report_not_identified(names, writers)
            return
        for pid, (proc, paths) in hits.items():
            self._suspend(names, pid, proc, paths)
