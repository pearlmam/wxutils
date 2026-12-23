# -*- coding: utf-8 -*-
  
import json
import os
import subprocess
import re
from pathlib import Path

try:
    from dmanage.dispatch import SubProcEngine, Dispatcher,get_dispatch_proxy,load_job_config
    from dmanage._compat import pyro_behavior,pyro_expose
except ImportError:
    raise ImportError("Package 'dmanage' must be installed to use the dispatch module. Install using pip install wxutils[dmanage]")

class WarpXEngine(SubProcEngine):
    def launch(self, job):
        """RPC endpoint to launch the simulation process."""
        
        run_dir = str(self.setup_workspace(job))
        
        #### open log file
        if job.log_path:
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = open(job.log_path, "w")
        
        #### generate run command
        command = []
        if job.nc>1:
            # command.extend(['mpiexec','-x', 'JOB_CONFIG','-np','%i'%job.nc])
            command.extend(['mpiexec','-np','%i'%job.nc])
        command.extend(['python',job.model_path.name])
        
        #### run job
        env = self._set_run_env(job)   # to pass arguments to simulation, doesnt work with mpi?
        proc = subprocess.Popen(
            command,
            cwd=run_dir,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,  # Redirect stderr into stdout
            start_new_session=True     # Decouples process group for clean killing
            )
        
        if log_file:
            log_file.close()
                
        self._procs[job.job_id] = proc
        print(f"{job.job_id} submitted with pid {proc.pid}")
        return str(proc.pid)
    
    def _set_run_env(self, job):
        params = getattr(job, "parameters", getattr(job, "params", {})).copy()
        params["_managed"] = True # flag to tell load_job_config JOB_CONFIG is neccessary
        
        job_config_json = json.dumps(params, default=str)
        return {**os.environ, "JOB_CONFIG": job_config_json}
    
    def setup_workspace(self, job,script_overwrite=False):
        """
        This overwrites the script itself to have parameters
        """
        run_dir = super().setup_workspace(job)
        if script_overwrite:
            params = getattr(job, "parameters", None) or getattr(job, "params", None) or {}
            if params:
                model_copy = run_dir / job.model_path.name
                patch_script_params(model_copy, params)

        return run_dir
    
    def teardown(self,job,**kwargs):
        print(f"{job.job_id} {job.status}")
    
    
@pyro_expose
@pyro_behavior(instance_mode="single")
class WarpXDispatcher(Dispatcher):
    def __init__(self, run_base_dir = None, max_concurrent_jobs: int = 2, poll_interval: float = 1.0):
        super().__init__(WarpXEngine(), run_base_dir,max_concurrent_jobs, poll_interval)
        self.model_include_patterns = None
        self.model_ignore_patterns.extend(['Backtrace*','warpx_used_inputs','diags'])


def patch_script_params(script_path: Path, params: dict) -> None:
    """Overwrites top-level `var = value` assignments in the copied script."""
    text = script_path.read_text(encoding="utf-8")

    for key, val in params.items():
        # Match lines starting with `key = ...` (preserving any trailing comment)
        pattern = rf"^({re.escape(key)}\s*=\s*)([^#\n]+?)(\s*#.*)?$"
        replacement = rf"\g<1>{repr(val)}\g<3>"

        new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
        if count == 0:
            raise KeyError(f"Parameter '{key}' not found in {script_path.name}")
        text = new_text

    script_path.write_text(text, encoding="utf-8")


def main(args=None):
    import sys
    from argparse import ArgumentParser
    try:
        import Pyro5.api
        defaultPyroDispatchHost = "127.0.0.1"
        defaultPyroDispatchPort = 44444
        defaultPyroDispatchName = "ProxyDispatch"

        Pyro5.api.config.PICKLE_ENABLE = False
    except ImportError:
        print(
            "Error: 'Pyro5' is required to launch the dispatch daemon CLI.\n"
            "Please install it using: pip install Pyro5 (or pip install .[pyro])",
            file=sys.stderr
        )
        sys.exit(1)
    
    parser = ArgumentParser(description="D-Manage proxy dispatch command line launcher.")
    parser.add_argument("-n", "--host", dest="host", default=defaultPyroDispatchHost, help="hostname to bind server on")
    parser.add_argument("-p", "--port", dest="port", type=int, default=defaultPyroDispatchPort, help="port to bind server on (0=random)")
    options = parser.parse_args(args)

    Pyro5.api.serve(
        {WarpXDispatcher: defaultPyroDispatchName},
        host=options.host,
        port=options.port,
        use_ns=False
    )

if __name__ == "__main__":
    main()