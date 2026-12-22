"""Known minimizers, active-set changes and signed-state failure controls."""
import os
import pytest
import torch
from mace_scf.electrostatics.cloudnet.optimizers import (
    OptimizerOptions, RowDomain, optimize, inspect_stationary,
)


def tensor(value):
    return torch.tensor(value, dtype=torch.float64, device=os.environ.get('CLOUDNET_TEST_DEVICE', 'cpu'))


@pytest.mark.parametrize('method', ['pgd', 'ncg', 'hybrid'])
@pytest.mark.parametrize('nonnegative', [True, False])
def test_known_projection_or_signed_optimum(method, nonnegative):
    target = tensor([[-.4, 1.4], [2., -1.]])
    initial = tensor([[1., 0.], [0., 1.]])
    fn = lambda x: .5 * (x-target).square().sum()
    result = optimize(fn, initial, method, nonnegative,
                      OptimizerOptions(step_size=.2, hybrid_start=2, tolerance=1e-9, max_steps=300))
    expected = tensor([[0., 1.], [1., 0.]]) if nonnegative else target
    assert result.status == 'stationary', (result.status, result.residual)
    torch.testing.assert_close(result.state, expected, atol=1e-8, rtol=0)
    assert RowDomain(nonnegative).feasibility(result.state) < 1e-12
    if not nonnegative:
        assert result.state.min() < 0 and result.state.max() > 1


@pytest.mark.parametrize('method', ['ncg', 'hybrid'])
def test_zero_weights_can_enter_and_active_weights_can_leave(method):
    target = tensor([[.2, .3, .5]])
    initial = tensor([[1., 0., 0.]])
    stiffness = tensor([[1., 3., 7.]])
    fn = lambda x: .5 * (stiffness*(x-target).square()).sum()
    result = optimize(fn, initial, method, True,
                      OptimizerOptions(step_size=.1, hybrid_start=0, tolerance=1e-9, max_steps=500))
    assert result.status == 'stationary', (result.status, result.residual)
    torch.testing.assert_close(result.state, target, atol=1e-8, rtol=0)
    assert result.counters['projected_steps'] > 0


def test_ncg_anisotropic_affine_quadratic():
    initial = tensor([[.8, .1, .1, 0.]])
    domain = RowDomain(False)
    basis = domain.basis(initial)
    target = tensor([[-.4, 1.3, .2, -.1]])
    rotation, _ = torch.linalg.qr(tensor([[1., 2., 4.], [2., 3., -1.], [-1., 2., 3.]]))
    h = rotation @ torch.diag(tensor([.01, 1., 10.])) @ rotation.T
    def fn(x):
        y = basis.T @ (x-target).reshape(-1)
        return .5 * y @ h @ y
    result = optimize(fn, initial, 'ncg', False,
                      OptimizerOptions(tolerance=1e-9, max_steps=500, wall_limit=30))
    assert result.status == 'stationary', (result.status, result.residual, result.steps)
    torch.testing.assert_close(result.state, target, atol=2e-7, rtol=0)
    assert result.steps < 200


@pytest.mark.parametrize('offset', [0., -1e6])
def test_ncg_line_search_handles_constant_energy_offset(offset):
    target = tensor([[.1, .35, .55]])
    initial = tensor([[.6, .3, .1]])
    fn = lambda x: .5 * (tensor([[.1, 2., 10.]])*(x-target).square()).sum() + offset
    result = optimize(fn, initial, 'ncg', False,
                      OptimizerOptions(tolerance=1e-8, max_steps=500, wall_limit=30))
    assert result.status == 'stationary', (result.status, result.residual)
    torch.testing.assert_close(result.state, target, atol=1e-7, rtol=0)


def test_ncg_handles_row_chemical_potential_offset():
    target=tensor([[.2,.3,.5]])
    initial=tensor([[.8,.1,.1]])
    def fn(x):
        return .5*(tensor([[.1,2.,10.]])*(x-target).square()).sum() + 100*(x.sum()-1)
    result=optimize(fn,initial,'ncg',True,OptimizerOptions(tolerance=1e-8,max_steps=500))
    assert result.status=='stationary', (result.status,result.residual)
    torch.testing.assert_close(result.state,target,atol=1e-7,rtol=0)


@pytest.mark.parametrize('method', ['pgd', 'ncg', 'hybrid'])
def test_unbounded_affine_problem_is_reported(method):
    initial = tensor([[.4, .6]])
    fn = lambda x: -(x-x.mean(-1, keepdim=True)).square().sum()
    result = optimize(fn, initial, method, False,
                      OptimizerOptions(max_steps=100, weight_limit=100., hybrid_start=2))
    assert result.status in ('weight_limit', 'energy_limit'), result.status
    assert abs(float(result.state.sum())-1) < 1e-9


def test_stationarity_does_not_certify_a_minimum():
    x = tensor([[.5, .5]])
    fn = lambda x: -(x[:, 0]-x[:, 1]).square().sum()
    result = optimize(fn, x, 'ncg', False)
    assert result.status == 'stationary'
    assert inspect_stationary(fn, result.state, False)['minimum_curvature'] < -1


@pytest.mark.parametrize('nonnegative', [True, False])
def test_pinned_rows(nonnegative):
    x = tensor([[1.], [1.]])
    result = optimize(lambda u:u.square().sum(), x, 'ncg', nonnegative)
    assert result.status == 'stationary' and result.steps == 0
    assert inspect_stationary(lambda u:u.square().sum(), x, nonnegative)['dimension'] == 0
