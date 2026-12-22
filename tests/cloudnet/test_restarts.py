import copy
import numpy as np
import pytest
import torch
from mace_scf.electrostatics.cloudnet.options import CloudSolveOptions, CloudResponseOptions
from mace_scf.electrostatics.cloudnet.relaxation import converge
from mace_scf.electrostatics.cloudnet.state import CloudConvergenceError


@pytest.mark.parametrize('method',['pgd','ncg'])
def test_saddle_restart_budget_and_replay(method):
    torch.set_default_dtype(torch.float64)
    initial = torch.full((2,2), .5)
    positions = torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    def energy(x):
        delta = x[:,0]-.5
        return (delta**4-.125*delta**2).sum()
    options = CloudSolveOptions(method=method,step_size=1.,max_steps=5000,tolerance=1e-10)
    rng = np.random.default_rng(42)
    before = copy.deepcopy(rng.bit_generator.state)
    result, report = converge(energy,initial,positions,options,CloudResponseOptions(),rng)
    assert report['restart_count'] == 1
    assert report['minimum_curvature'] > 0
    torch.testing.assert_close((result.state[:,0]-.5).abs(),torch.full((2,),.25),atol=2e-8,rtol=0)
    rng.bit_generator.state = before
    replay, replay_report = converge(energy,initial,positions,options,CloudResponseOptions(),rng)
    torch.testing.assert_close(result.state,replay.state,atol=0,rtol=0)
    # Timings are observations, not part of deterministic solver replay.
    for report_ in (report,replay_report):
        for attempt in report_['solve_attempts']: attempt.pop('solve_seconds')
    assert report == replay_report
    with pytest.raises(CloudConvergenceError,match='budget exhausted'):
        converge(energy,initial,positions,CloudSolveOptions(method=method,max_saddle_restarts=0),CloudResponseOptions(),rng)
    # No eligible graph edges: bounded failure with all failed attempts saved.
    with pytest.raises(CloudConvergenceError,match='budget exhausted') as error:
        converge(energy,initial,positions*20,options,CloudResponseOptions(),rng)
    assert len(error.value.cloud_diagnostics['saddle_restarts']) == 3
