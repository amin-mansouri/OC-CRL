import logging
import shlex
import subprocess


log = logging.getLogger(__name__)


class LocalLauncher:
    def __init__(self, work_dir, script):
        self.work_dir = work_dir
        self.script = shlex.split(script)

    def run_worker(self, idx, config):
        args = [f"{key}={value}" for key, value in config.items()]
        command = [*self.script, *args]
        log.info("[Sample %s] Executing command: %s", idx, shlex.join(command))
        subprocess.run(command, cwd=self.work_dir, check=True)
