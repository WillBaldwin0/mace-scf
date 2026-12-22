"""Numerical acceptance checks for input replay and both force derivatives."""
import copy
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.io import read, write
from mace.data import KeySpecification
from mace.data.utils import config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric
from mace_scf.data.cloud_inputs import CloudAtomicData, add_cloud_keys
from mace_scf.electrostatics.cloudnet.initialization import initialize_restricted, perturb_rows
from mace_scf.electrostatics.cloudnet.options import CloudTrainingOptions
from mace_scf.utils.model_training_wrappers import CloudWrapper
from test_cloudnet import small_model, context


@pytest.fixture(autouse=True)
def precision():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(12)


def graph(atoms):
    keys = KeySpecification()
    keys.update(info_keys={'total_charge': 'total_charge'}, arrays_keys={})
    add_cloud_keys(keys)
    return CloudAtomicData.from_config(config_from_atoms(atoms, keys), AtomicNumberTable([1,8]), 4.)


def batch(atoms):
    return next(iter(torch_geometric.DataLoader([graph(a) for a in atoms], batch_size=len(atoms)))).to_dict()


def test_perturbation_locality_and_duplicate_breaking():
    pos = np.array([[0,0,0],[5,0,0],[10,0,0],[30,0,0]],float)
    initial = np.array([[1,0,0,0],[1,0,0,0],[.5,.5,0,0],[0,0,0,1]],float)
    rng = np.random.default_rng(42)
    before = copy.deepcopy(rng.bit_generator.state)
    perturbed, report = perturb_rows(initial,pos,rng)
    assert not np.array_equal(perturbed[0],perturbed[1])
    assert perturbed[0,2] == 0  # one-hop only, despite transitive connectivity
    assert perturbed[2,2] > 0
    np.testing.assert_array_equal(perturbed[3],initial[3])
    np.testing.assert_allclose(perturbed.sum(1),1,atol=1e-15)
    assert (perturbed >= 0).all()
    rng.bit_generator.state = before
    np.testing.assert_array_equal(perturbed,perturb_rows(initial,pos,rng)[0])
    reconstructed = initial.copy()
    for row, transfers in enumerate(report['transfers']):
        for item in transfers:
            amount = initial[row,item['source']] * item['fraction']
            reconstructed[row,item['source']] -= amount
            reconstructed[row,item['neighbours']] += amount*np.array(item['distribution'])
    np.testing.assert_array_equal(perturbed,reconstructed)
    # Even a uniform two-site row changes when both sites have one neighbour.
    split,_=perturb_rows(np.array([[.5,.5],[.5,.5]]),pos[:2],rng)
    assert not np.array_equal(split[0],split[1])


def test_matching_transitive_edges_and_permutations():
    r=np.array([[0,0,0],[5,0,0],[10,0,0]],float)
    w,record=initialize_restricted(r,[1,2,1],[0,2,0],2,perturbation=0)
    assert record['fragments'][0]['pairs'] == [(0,2)]
    np.testing.assert_array_equal(w,[[.5,0,.5]])
    order=[2,0,1]
    wp,_=initialize_restricted(r[order],np.array([1,2,1])[order],np.array([0,2,0])[order],2,perturbation=0)
    np.testing.assert_array_equal(wp,w[:,order])
    # Exact graph boundary is included; immediately outside is fragmented.
    initialize_restricted([[0,0,0],[6,0,0]],[1,1],[0,0],0)
    with pytest.raises(ValueError,match='Odd electron'):
        initialize_restricted([[0,0,0],[6.0001,0,0]],[1,1],[0,0],0)


def test_preprocessing_roundtrip_and_spin_validation(tmp_path):
    source=tmp_path/'source.xyz'
    atoms=Atoms('OH2',positions=[[0,0,0],[1,0,0],[0,1,0]])
    atoms.info.update(total_charge=0,N_alpha=5,N_beta=5,reference_energy=-12.3)
    atoms.arrays['oxidation_states']=np.array([-2,1,1])
    atoms.arrays['reference_forces']=np.arange(9.).reshape(3,3)
    write(source,[atoms],format='extxyz')
    original=source.read_bytes()
    output=tmp_path/'prepared.xyz'
    script=Path(__file__).resolve().parents[2]/'scripts/initialize_clouds.py'
    subprocess.run([sys.executable,str(script),'--input',str(source),'--output',str(output),'--effective-charges','{"1":1,"8":2}','--html',str(tmp_path/'inspection.html')],check=True)
    loaded=read(output)
    assert source.read_bytes() == original
    assert loaded.info['N_alpha'] == 5 and loaded.info['cloud_N_alpha'] == 2
    assert loaded.info['reference_energy'] == atoms.info['reference_energy']
    np.testing.assert_array_equal(loaded.arrays['reference_forces'],atoms.arrays['reference_forces'])
    report=json.loads(Path(str(output)+'.json').read_text())['frames'][0]
    np.testing.assert_array_equal(loaded.info['cloud_initial_pairs'],report['weights'])
    assert report['perturbation']['transfers']
    data=graph(loaded)
    assert data.cloud_has_pairs.item() and data.cloud_pair_size.item() == 6
    loaded.info['spin_difference']=2
    with pytest.raises(ValueError,match='Inconsistent'):
        graph(loaded)
    del loaded.info['spin_difference']
    loaded.info['cloud_initial_pairs']=[[1,0], [1,0]]
    with pytest.raises(ValueError,match='dense'):
        graph(loaded)


def dimer():
    atoms=Atoms('HO',positions=[[0,0,0],[1.5,.1,0]])
    atoms.info.update(total_charge=1,spin_difference=0,cloud_initial_pairs=np.array([[.4,.6]]))
    return atoms


@pytest.mark.parametrize('mode,method,parameter_kind',[
    ('self_consistent','pgd','cloud'),('self_consistent','ncg','cloud'),
    ('self_consistent','ncg','mace'),('unrolled','pgd','cloud')])
def test_full_model_loss_derivatives_and_force(mode,method,parameter_kind):
    model=small_model()
    # Retaining self interaction gives this heteronuclear one-pair fixture a
    # strict interior minimum (x near 1/4), rather than a pinned oxygen state.
    model.cloud_energy.electrostatics.electron_self_interaction = True
    with torch.no_grad():
        for p in model.cloud_energy.functionals.parameters(): p.mul_(.1)
    opts=CloudTrainingOptions(mode=mode,solve={'method':method,'tolerance':1e-10,'max_steps':3000,'steps':3,'initialization':'explicit'})
    wrapper=CloudWrapper(None,{'forces':True},opts)
    atoms=dimer()
    result=wrapper(model,batch([atoms]),True)
    if mode=='self_consistent':
        assert result['cloud_diagnostics'][0]['response_dimension'] > 0
        assert result['cloud_diagnostics'][0]['minimum_curvature'] > 0
    else:
        assert result['cloud_diagnostics'][0]['steps'] == 3
    eps=1e-4
    plus,minus=atoms.copy(),atoms.copy()
    plus.positions[1,0]+=eps; minus.positions[1,0]-=eps
    fd=-(wrapper(model,batch([plus]))['energy']-wrapper(model,batch([minus]))['energy'])/(2*eps)
    torch.testing.assert_close(result['forces'][1,0],fd[0],atol=2e-6,rtol=2e-5)
    parameter=(model.cloud_energy.functionals.atomic[-1].weight if parameter_kind=='cloud'
               else model.node_embedding.linear.weight)
    direction=torch.randn_like(parameter)
    direction/=direction.norm()
    objectives={key:result[key].square().sum() for key in ['energy','forces','density_coefficients','dipole']}
    analytic={key:float((torch.autograd.grad(value,parameter,retain_graph=True)[0]*direction).sum()) for key,value in objectives.items()}
    values=[]
    original=parameter.detach().clone()
    for sign in [1,-1]:
        with torch.no_grad(): parameter.copy_(original+sign*eps*direction)
        output=wrapper(model,batch([atoms]))
        values.append({key:float(output[key].square().sum().detach()) for key in objectives})
    with torch.no_grad(): parameter.copy_(original)
    for key in objectives:
        finite=(values[0][key]-values[1][key])/(2*eps)
        assert analytic[key] == pytest.approx(finite,abs=3e-6,rel=3e-4), key


@pytest.mark.parametrize('method',['pgd','ncg'])
def test_isolated_spin_and_empty_electrons(method):
    from mace_scf.electrostatics.cloudnet.energy import CloudEnergy
    from mace_scf.electrostatics.cloudnet.options import CloudModelOptions
    energy=CloudEnergy(6,CloudModelOptions(pooling='learned',whole_cloud=True,spreading=True))
    c=context(1,2,0)
    e,_=energy(c,torch.ones(2,1),False)
    c.n_alpha,c.n_beta=0,2
    torch.testing.assert_close(e,energy(c,torch.ones(2,1),False)[0])
    c.n_alpha,c.n_beta=0,0
    empty=energy(c,torch.empty(0,1),False)[0]
    assert torch.isfinite(empty)
    atoms=Atoms('O',positions=[[0,0,0]])
    atoms.info.update(total_charge=2,spin_difference=0,cloud_initial_pairs=np.empty((0,1)))
    model=small_model()
    out=CloudWrapper(None,{'forces':True},CloudTrainingOptions(solve={'method':method}))(model,batch([atoms]),True)
    torch.testing.assert_close(out['density_coefficients'],torch.tensor([[2.]]))
    assert torch.isfinite(out['forces']).all()


@pytest.mark.parametrize('mode,method',[('self_consistent','pgd'),('self_consistent','ncg'),('unrolled','pgd')])
def test_all_optional_heads_force_training(mode,method):
    from mace_scf.electrostatics.cloudnet.functionals import CloudFunctionals
    from mace_scf.electrostatics.cloudnet.options import CloudModelOptions
    model=small_model()
    model.cloud_energy.electrostatics.electron_self_interaction=True
    model.cloud_energy.functionals=CloudFunctionals(8,CloudModelOptions(pooling='learned',whole_cloud=True,spreading=True,head_width=8))
    with torch.no_grad():
        for p in model.cloud_energy.functionals.parameters(): p.mul_(.1)
    opts=CloudTrainingOptions(mode=mode,solve={'method':method,'initialization':'explicit','max_steps':3000,'steps':2,'tolerance':1e-8})
    result=CloudWrapper(None,{'forces':True},opts)(model,batch([dimer()]),True)
    loss=sum(result[key].square().sum() for key in ['energy','forces','density_coefficients','dipole'])
    loss.backward()
    for name,p in model.cloud_energy.functionals.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(),name
        assert p.grad.abs().sum()>0,name
    mapped=model.cloud_energy.functionals.phi(torch.tensor([0.,.2,1.]))
    torch.testing.assert_close(mapped[0],torch.zeros(8),rtol=0,atol=0)
    torch.testing.assert_close(mapped[:,0],torch.tensor([0.,.2,1.]),rtol=0,atol=0)


def test_gaussian_reference_and_coincident_derivatives():
    import math
    from scipy.constants import elementary_charge,epsilon_0
    from mace_scf.electrostatics.cloudnet.electrostatics import GaussianElectrostatics
    ke=elementary_charge/(4*math.pi*epsilon_0)*1e10
    for distance in [0.,2.,20.]:
        r=torch.tensor([[0.,0.,0.],[distance,0.,0.]],requires_grad=True)
        z=torch.tensor([1.,2.]); w=torch.tensor([[.3,.7],[.6,.4]],requires_grad=True)
        j0=ke/math.sqrt(math.pi)
        jpair=j0 if distance==0 else ke*math.erf(distance/2)/distance
        j=torch.tensor([[j0,jpair],[jpair,j0]])
        q=z-w.sum(0)
        expected=.5*q@j@q-.5*(z.square()*j.diag()).sum()-.5*torch.einsum('ai,ij,aj->',w,j,w)
        actual=GaussianElectrostatics()(r,z,w)
        torch.testing.assert_close(actual,expected,rtol=2e-8,atol=1e-8)
        force=-torch.autograd.grad(actual,r,create_graph=True)[0]
        assert torch.isfinite(force).all()
        assert torch.isfinite(torch.autograd.grad(force.sum(),r)[0]).all()


def test_spreading_cutoff_is_c2():
    from mace_scf.electrostatics.cloudnet.functionals import CloudFunctionals
    from mace_scf.electrostatics.cloudnet.options import CloudModelOptions
    module=CloudFunctionals(6,CloudModelOptions(spreading=True))
    c=context(2)
    c.cutoff=4.
    w=torch.tensor([[.4,.6],[.6,.4]])
    for offset in [-1e-6,0.,1e-6]:
        d=torch.tensor(4.+offset,requires_grad=True)
        zero=d*0
        c.positions=torch.stack((torch.stack((zero,zero,zero)),torch.stack((d,zero,zero))))
        e=module(c,w)['spreading']
        first=torch.autograd.grad(e,d,create_graph=True)[0]
        second=torch.autograd.grad(first,d,create_graph=True)[0]
        third=torch.autograd.grad(second,d)[0]
        assert abs(float(e.detach()))<1e-12
        assert abs(float(first.detach()))<1e-9
        assert abs(float(second.detach()))<1e-5
        assert torch.isfinite(third)
        # The quintic is C2, not C3. Only smooth-branch third derivatives are used.


@pytest.mark.parametrize('mode',['self_consistent','unrolled'])
def test_full_model_rotation_translation_permutation_and_batch(mode):
    model=small_model()
    model.cloud_energy.electrostatics.electron_self_interaction=True
    wrapper=CloudWrapper(None,{'forces':True},CloudTrainingOptions(mode=mode,solve={'initialization':'explicit','max_steps':3000,'tolerance':1e-9}))
    atoms=dimer()
    reference=wrapper(model,batch([atoms]),False)
    rotation=torch.linalg.qr(torch.randn(3,3)).Q
    shift=torch.tensor([2.,-3.,1.])
    moved=atoms.copy()
    moved.positions=atoms.positions@rotation.numpy()+shift.numpy()
    transformed=wrapper(model,batch([moved]),False)
    torch.testing.assert_close(reference['energy'],transformed['energy'],atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(reference['forces']@rotation,transformed['forces'],atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(reference['dipole']@rotation+shift,transformed['dipole'],atol=1e-8,rtol=1e-8)
    permuted=atoms[[1,0]]
    permuted.info['cloud_initial_pairs']=atoms.info['cloud_initial_pairs'][:,[1,0]]
    other=wrapper(model,batch([permuted]),False)
    torch.testing.assert_close(reference['energy'],other['energy'],atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(reference['density_coefficients'][[1,0]],other['density_coefficients'],atol=1e-8,rtol=1e-8)
    joined=wrapper(model,batch([atoms,permuted]),False)
    torch.testing.assert_close(joined['energy'],torch.cat((reference['energy'],other['energy'])),atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(joined['forces'],torch.cat((reference['forces'],other['forces'])),atol=1e-8,rtol=1e-8)
