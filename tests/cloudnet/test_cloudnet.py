import copy
import numpy as np
import pytest
import torch
from e3nn import o3
from mace import modules
from mace.data import KeySpecification
from mace.data.utils import config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric
from ase import Atoms
from mace_scf.data.cloud_inputs import CloudAtomicData, add_cloud_keys
from mace_scf.electrostatics.cloudnet.initialization import initialize_restricted, spin_counts
from mace_scf.electrostatics.cloudnet.options import CloudModelOptions, CloudSolveOptions, CloudResponseOptions, CloudTrainingOptions
from mace_scf.electrostatics.cloudnet.state import CloudContext, CloudConvergenceError, project_simplex, tangent_basis
from mace_scf.electrostatics.cloudnet.energy import CloudEnergy
from mace_scf.electrostatics.cloudnet.minimization import minimize
from mace_scf.electrostatics.cloudnet.response import attach_response, partial_force_bridge
from mace_scf.electrostatics.cloudnet.model import CloudMACE
from mace_scf.utils.model_training_wrappers import make_model_wrapper, CloudWrapper


@pytest.fixture(autouse=True)
def precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(12)


def test_initialization_and_failures():
    r = np.array([[0,0,0], [1,0,0], [3,0,0], [4,0,0]], dtype=float)
    w, report = initialize_restricted(r, np.ones(4), np.zeros(4), 0, perturbation=0)
    np.testing.assert_array_equal(w, [[.5,.5,0,0],[0,0,.5,.5]])
    assert report['fragments'][0]['cost_A2'] == 2
    localized, rec = initialize_restricted(r, np.ones(4), np.zeros(4), 0, mode='localized', perturbation=0)
    assert np.all((localized == 0) | (localized == 1))
    assert len(rec['fragments'][0]['endpoints']) == 2
    with pytest.raises(ValueError, match='Odd electron'):
        initialize_restricted([[0,0,0],[10,0,0]], [1,1], [0,0], 0)
    with pytest.raises(ValueError, match='zero spin'):
        initialize_restricted(r, np.ones(4), np.zeros(4), 0, spin_difference=2)
    assert spin_counts([2,1,1,1], 1, 0) == (2,2)
    # Checkpointing reproduces stochastic tied matching and endpoint selection.
    rng = np.random.default_rng(42)
    before = copy.deepcopy(rng.bit_generator.state)
    first, _ = initialize_restricted(np.zeros((4,3)), np.ones(4), np.zeros(4), 0, rng, 'localized')
    rng.bit_generator.state = before
    second, _ = initialize_restricted(np.zeros((4,3)), np.ones(4), np.zeros(4), 0, rng, 'localized')
    np.testing.assert_array_equal(first, second)


def test_simplex_and_basis():
    x = project_simplex(torch.tensor([[2.,-1.,.2],[.4,.4,.4]]))
    torch.testing.assert_close(x.sum(-1), torch.ones(2))
    basis = tangent_basis(x, 1e-10)
    torch.testing.assert_close(basis.T @ basis, torch.eye(2))
    assert torch.all(x >= 0)


def context(n=3, na=1, nb=1):
    return CloudContext(torch.tensor([[0.,0.,0.],[1.3,.1,0.],[2.2,-.4,.3]])[:n].clone().requires_grad_(), torch.randn(n,6), torch.ones(n), torch.tensor(.7), na, nb, 'test', 4.)


@pytest.mark.parametrize('self_interaction', [False, True])
def test_coulomb_self_bookkeeping(self_interaction):
    from mace_scf.electrostatics.cloudnet.electrostatics import GaussianElectrostatics
    c = context()
    w = torch.tensor([[.2,.3,.5],[.6,.1,.3]], requires_grad=True)
    module = GaussianElectrostatics(1., self_interaction)
    # Independently reconstruct J from backend unit-source bilinear energies.
    backend = module.backend
    batch = torch.zeros(3, dtype=torch.long)
    def full(q):
        return backend(q[:,None], c.positions, batch).sum()
    eye = torch.eye(3)
    j = torch.stack([torch.stack([full(eye[a]+eye[b])-full(eye[a])-full(eye[b]) for b in range(3)]) for a in range(3)])
    q = c.nuclear_charges - w.sum(0)
    expected = .5*q@j@q - .5*(c.nuclear_charges.square()*j.diag()).sum()
    if not self_interaction:
        expected = expected - .5*torch.einsum('ai,ij,aj->', w,j,w)
    actual = module(c.positions,c.nuclear_charges,w)
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual,w,create_graph=True)
    analytic = -(j@q)[None,:].expand_as(w) - (0 if self_interaction else w@j)
    torch.testing.assert_close(grad,analytic)
    assert torch.isfinite(torch.autograd.grad(grad.sum(),c.positions)[0]).all()


@pytest.mark.parametrize('pooling', ['fixed','learned'])
def test_functional_symmetries_and_optional_terms(pooling):
    c = context(3, 2, 1)
    energy = CloudEnergy(6, CloudModelOptions(pooling=pooling, whole_cloud=True, spreading=True))
    w = torch.tensor([[.2,.3,.5],[.6,.1,.3],[.3,.4,.3]], requires_grad=True)
    e, terms = energy(c,w,False)
    swapped = copy.copy(c)
    swapped.n_alpha, swapped.n_beta = 1, 2
    torch.testing.assert_close(e,energy(swapped,torch.cat((w[2:],w[:2])),False)[0])
    torch.testing.assert_close(e,energy(c,w[[1,0,2]],False)[0])
    shifted = copy.copy(c)
    shifted.positions = c.positions + torch.tensor([2.,-3.,5.])
    torch.testing.assert_close(e,energy(shifted,w,False)[0])
    perm = torch.tensor([2,0,1])
    shuffled = copy.copy(c)
    shuffled.positions, shuffled.features, shuffled.nuclear_charges = c.positions[perm], c.features[perm], c.nuclear_charges[perm]
    torch.testing.assert_close(e,energy(shuffled,w[:,perm],False)[0])
    assert terms['compactness'] > 0 and terms['spreading'] < 0
    gradient = torch.autograd.grad(e,w,create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(gradient.sum(),w)[0]).all()


def test_implicit_force_parameter_gradient():
    # Planned shifted quadratic: missing state response halves dF/dtheta.
    theta = torch.tensor(.1,requires_grad=True)
    r = torch.tensor(2.,requires_grad=True)
    def energy(w):
        return .5*(w[0,0]-.5)**2-theta*r*(w[0,0]-.5)
    options = CloudSolveOptions(tolerance=1e-11, max_steps=1000, step_size=1.)
    root = minimize(energy,torch.tensor([[.5,.5]]),options).state
    torch.testing.assert_close(root,torch.tensor([[.7,.3]]),atol=3e-11,rtol=0)
    live, report = attach_response(energy,root,CloudResponseOptions())
    assert report['response_dimension'] == 1
    trial = root.detach().requires_grad_()
    force = -torch.autograd.grad(energy(trial),r,create_graph=True)[0]
    force = partial_force_bridge(force,[trial],[live])
    torch.testing.assert_close(force,torch.tensor(.02),atol=1e-10,rtol=0)
    derivative = torch.autograd.grad(force,theta)[0]
    torch.testing.assert_close(derivative,torch.tensor(.4),atol=1e-9,rtol=0)


def test_unrolled_total_derivative():
    theta = torch.tensor(.2,requires_grad=True)
    def run(r):
        fn=lambda w: .5*(w[0,0]-.5)**2-theta*r*w[0,0]
        state=minimize(fn,torch.tensor([[.5,.5]]),CloudSolveOptions(steps=3,step_size=.3),True).state
        return fn(state)
    r=torch.tensor(1.,requires_grad=True)
    force=-torch.autograd.grad(run(r),r,create_graph=True)[0]
    eps=1e-5
    finite=-(run(r.detach()+eps)-run(r.detach()-eps))/(2*eps)
    torch.testing.assert_close(force,finite,atol=1e-9,rtol=1e-7)
    assert torch.isfinite(torch.autograd.grad(force,theta)[0])


def test_response_rejects_bad_faces():
    with pytest.raises(CloudConvergenceError,match='strict face'):
        attach_response(lambda w: -(w[0,0]-.5)**2,torch.tensor([[.5,.5]]),CloudResponseOptions())
    with pytest.raises(CloudConvergenceError,match='KKT'):
        attach_response(lambda w: (w[0,0]-1)**2,torch.tensor([[1.,0.]]),CloudResponseOptions())


def small_model():
    return CloudMACE(cloud_options={'effective_nuclear_charges':{1:1,8:2}, 'head_width':8},r_max=4.,num_bessel=4,num_polynomial_cutoff=5,max_ell=1,interaction_cls=modules.interaction_classes['RealAgnosticResidualInteractionBlock'],interaction_cls_first=modules.interaction_classes['RealAgnosticInteractionBlock'],num_interactions=2,num_elements=2,hidden_irreps=o3.Irreps('4x0e+4x1o'),MLP_irreps=o3.Irreps('4x0e'),atomic_energies=np.zeros(2),avg_num_neighbors=2.,atomic_numbers=[1,8],correlation=2,gate=torch.nn.functional.silu,radial_MLP=[8])


def water_batch():
    configs=[]
    for protonated in [False,True]:
        atoms=Atoms('OH3' if protonated else 'OH2',positions=[[0,0,0],[1,0,0],[0,1,0],[-1,0,0]][:4 if protonated else 3])
        atoms.info.update(total_charge=int(protonated),N_alpha=2,N_beta=2)
        atoms.arrays['oxidation_states']=np.asarray([-2]+[1]*(len(atoms)-1))
        keys=KeySpecification()
        keys.update(info_keys={'total_charge':'total_charge'}, arrays_keys={})
        add_cloud_keys(keys)
        configs.append(CloudAtomicData.from_config(config_from_atoms(atoms,keys),AtomicNumberTable([1,8]),4.))
    return next(iter(torch_geometric.dataloader.DataLoader(configs, batch_size=len(configs)))).to_dict()


@pytest.mark.parametrize('mode',['self_consistent','unrolled'])
def test_model_batch_backward_checkpoint_and_optimizer(mode):
    from types import SimpleNamespace
    from mace_scf.utils.run_train_utils import get_param_options
    model=small_model()
    batch=water_batch()
    opts=CloudTrainingOptions(mode=mode,solve={'tolerance':1e-7,'max_steps':2000,'steps':2})
    wrapper=make_model_wrapper(model,None,{'forces':True},cloud_training_options=opts)
    assert isinstance(wrapper,CloudWrapper)
    initial_rng = model.get_extra_state()
    output=wrapper(model,batch,training=True)
    q=output['density_coefficients'][:,0]
    torch.testing.assert_close(torch.stack((q[:3].sum(),q[3:].sum())),torch.tensor([0.,1.]))
    loss=output['energy'].square().sum()+output['forces'].square().sum()+output['dipole'].square().sum()+q.square().sum()
    loss.backward()
    for module in [model.node_embedding,model.interactions,model.products,model.readouts,model.cloud_energy]:
        grads=[p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum()>0 for g in grads)
    options=get_param_options(model,SimpleNamespace(model='CloudMACE',weight_decay=0.,lr=.001,amsgrad=False,beta=.9,beta_two=.999))
    parameters=[p for group in options['params'] for p in group['params']]
    assert len(set(map(id,parameters))) == len(parameters)
    assert set(map(id,parameters)) == set(map(id,model.parameters()))
    checkpoint=copy.deepcopy(model.state_dict())
    model.initialization_rng(0).random(5)
    model.load_state_dict(checkpoint)
    assert model.get_extra_state() == checkpoint['_extra_state']
    model.set_extra_state(initial_rng)
    before=model.get_extra_state()
    for p in model.parameters(): p.requires_grad_(False)
    evaluated=wrapper(model,water_batch(),training=False)
    assert model.get_extra_state() == before
    torch.testing.assert_close(output['energy'],evaluated['energy'])
