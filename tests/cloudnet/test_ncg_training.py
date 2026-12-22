"""NCG training dispatch and detached-kernel equivalence."""
import os
import pytest
import torch
from mace_scf.electrostatics.cloudnet.energy import CloudEnergy
from mace_scf.electrostatics.cloudnet.options import CloudModelOptions, CloudSolveOptions, CloudTrainingOptions
from mace_scf.electrostatics.cloudnet.minimization import minimize
from mace_scf.electrostatics.cloudnet.state import CloudConvergenceError
from test_cloudnet import context


@pytest.mark.parametrize('restricted',[True,False])
@pytest.mark.parametrize('self_interaction',[True,False])
def test_cached_inner_matches_live_weight_derivatives(restricted,self_interaction):
    torch.set_default_dtype(torch.float64)
    device=os.environ.get('CLOUDNET_TEST_DEVICE','cpu')
    c=context(3,2,2)
    for key in ['positions','features','nuclear_charges','local_energy']:
        setattr(c,key,getattr(c,key).to(device))
    options=CloudModelOptions(whole_cloud=True,spreading=True,head_width=8,
                             electron_self_interaction=self_interaction)
    module=CloudEnergy(6,options).to(device)
    x=torch.rand(2 if restricted else 4,3,device=device)
    x=(x/x.sum(-1,keepdim=True)).detach().requires_grad_()
    cache=module.inner_energy(c,restricted)
    expected=module(c,x,restricted)[0]-c.local_energy
    actual=cache(x)
    torch.testing.assert_close(actual,expected,atol=2e-10,rtol=0)
    ga=torch.autograd.grad(actual,x,create_graph=True)[0]
    gb=torch.autograd.grad(expected,x,create_graph=True)[0]
    torch.testing.assert_close(ga,gb,atol=2e-10,rtol=0)
    direction=torch.randn_like(x)
    ha=torch.autograd.grad((ga*direction).sum(),x)[0]
    hb=torch.autograd.grad((gb*direction).sum(),x)[0]
    torch.testing.assert_close(ha,hb,atol=2e-9,rtol=0)


def test_ncg_dispatch_failure_and_unrolled_rejection():
    torch.set_default_dtype(torch.float64)
    x=torch.tensor([[1.,0.]])
    with pytest.raises(ValueError,match='differentiable pgd'):
        CloudTrainingOptions(mode='unrolled',solve={'method':'ncg'})
    with pytest.raises(CloudConvergenceError,match='iteration_limit'):
        minimize(lambda u: (u-torch.tensor([[.3,.7]])).square().sum(),x,
                 CloudSolveOptions(method='ncg',max_steps=1,step_size=.01))
    options=CloudSolveOptions(method='ncg',probe_step=.3,tolerance=1e-10)
    result=minimize(lambda u:(u-torch.tensor([[.3,.7]])).square().sum(),x,options)
    torch.testing.assert_close(result.state,torch.tensor([[.3,.7]]),atol=1e-9,rtol=0)
    assert result.method=='ncg' and not result.state.requires_grad
