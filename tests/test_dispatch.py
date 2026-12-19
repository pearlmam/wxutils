# -*- coding: utf-8 -*-
import pytest
import shutil
import threading
import time
try:
    import Pyro5.api
    HAS_PYRO5 = True
except ImportError:
    HAS_PYRO5 = False
    pass
#from pathlib import Path
from wxutils.dispatch import WarpXDispatcher
from pywarpx import picmi
from pathlib import Path

constants = picmi.constants

host= '127.0.0.1'
port = 44444
script_dir = Path(__file__).parent.resolve()
model_path = script_dir / "test_model/test_model.py"

run_base_dir = script_dir / "data/"
job_parameters = [{'epsilon0':constants.ep0, 'epsilon1':constants.ep0*10},
                  {'epsilon0':constants.ep0, 'epsilon1':constants.ep0*20}]

def wait_for_jobs(dispatch, timeout=30.0, poll_interval=0.1):
    """Poll a local Dispatcher or Pyro5 Proxy until no jobs are active."""
    active_states = {"PENDING", "RUNNING", "QUEUED", "SUBMITTED"}
    start = time.time()

    while True:
        jobs = dispatch.get_jobs()
        if jobs and all(j["status"] not in active_states for j in jobs):
            return jobs

        if time.time() - start > timeout:
            statuses = [j["status"] for j in jobs]
            raise TimeoutError(
                f"Jobs did not finish within {timeout}s. Last statuses: {statuses}"
            )

        time.sleep(poll_interval)

@pytest.fixture
def dispatch_rpc_uri():  # or use request.param / a fixed value
    """Start a local Pyro5 daemon hosting a configured WarpXDispatcher."""
    if not HAS_PYRO5:
        pytest.skip("Pyro5 is not installed")

    from dmanage.utils.serializers import register_core_serializers
    register_core_serializers()

    # Pass your parameter(s) when instantiating
    dispatcher = WarpXDispatcher(run_base_dir=run_base_dir)  # <-- your args here

    daemon = Pyro5.api.Daemon(host="127.0.0.1", port=44444)
    uri = daemon.register(dispatcher, objectId="ProxyDispatch")

    thread = threading.Thread(target=daemon.requestLoop, daemon=True)
    thread.start()

    try:
        yield uri
    finally:
        daemon.shutdown()
        thread.join(timeout=2)
        daemon.close()

def test_dispatch():
    """Local (non-RPC) dispatch test."""
    shutil.rmtree(run_base_dir, ignore_errors=True)
    dispatch = WarpXDispatcher(run_base_dir=run_base_dir)
    dispatch.set_poll_interval(1.0)
    for job_parameter in job_parameters:
        dispatch.create_job(model_path, job_params=job_parameter, nc=1)
    jobs = dispatch.get_jobs()
    assert jobs[0]["status"] == "PENDING"
    dispatch.submit_pending()
    finished_jobs = wait_for_jobs(dispatch,timeout=7.0)
    assert all(j["status"] == "COMPLETED" for j in finished_jobs)
    # dispatch.verify_jobs()
    # dispatch.delete_run_base()
    
def test_dispatch_rpc(dispatch_rpc_uri):
    """Test dispatch over Pyro5 RPC without dmanage-factory."""
    shutil.rmtree(run_base_dir, ignore_errors=True)
    with Pyro5.api.Proxy(dispatch_rpc_uri) as dispatch:
        dispatch.set_poll_interval(1.0)

        for job_parameter in job_parameters:
            # Passing `model_path` (a Path) verifies the PathStr serializer hook
            dispatch.create_job(model_path, job_params=job_parameter, nc=1)

        jobs = dispatch.get_jobs()
        assert len(jobs) >= len(job_parameters)
        assert jobs[0]["status"] == "PENDING"
        dispatch.submit_pending()
        finished_jobs = wait_for_jobs(dispatch,timeout=5.0)
        assert all(j["status"] == "COMPLETED" for j in finished_jobs)
        #dispatch.verify_jobs()
        #dispatch.delete_run_base()
    
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--pdb"])
    
    # shutil.rmtree(run_base_dir, ignore_errors=True)
    # uri = "PYRO:ProxyDispatch@localhost:44444"
    # dispatch =  Pyro5.api.Proxy(uri=uri)
    # dispatch = WarpXDispatcher(run_base_dir=run_base_dir)
    # dispatch.set_poll_interval(1.0)
    # for job_parameter in job_parameters:
    #     job_info_local = dispatch.create_job(model_path, job_params=job_parameter,nc=2)
    # jobs = dispatch.get_jobs()
    # job_ids = dispatch.get_ids()
    # dispatch.submit_pending()
    # # jobs = dispatch.get_jobs()
    # # dispatch.kill_active_jobs()
    # # dispatch.stop_scheduler()
    
    
    