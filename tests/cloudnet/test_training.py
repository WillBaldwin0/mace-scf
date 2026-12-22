"""Actual CLI training, stage switching, EMA exports and exact continuation."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
import yaml
from ase.io import write, read
from mace_scf.utils.model_training_wrappers import CloudWrapper
from mace_scf.electrostatics.cloudnet.options import CloudTrainingOptions
from test_cloudnet import small_model
from test_acceptance import dimer, batch

REPO=Path(__file__).resolve().parents[2]


def run(config, directory):
    directory.mkdir(parents=True,exist_ok=True)
    config=copy.deepcopy(config)
    config['work_dir']=str(directory)
    file=directory/'config.yaml'
    file.write_text(yaml.safe_dump(config,sort_keys=False))
    with (directory/'stdout.txt').open('a') as log:
        result=subprocess.run([sys.executable,str(REPO/'scripts/run_train.py'),'--config',str(file)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode == 0, (directory/'stdout.txt').read_text()[-6000:]


def state(directory,stage):
    path=next((directory/'checkpoints').glob(f'*_{stage}.cloud_resume.pt'))
    return torch.load(path,weights_only=False,map_location='cpu')


@pytest.mark.parametrize('method',['pgd','ncg'])
def test_training_stages_export_and_resume(tmp_path,method):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(12)
    teacher=small_model()
    teacher.cloud_energy.electrostatics.electron_self_interaction=True
    oracle=CloudWrapper(None,{'forces':True},CloudTrainingOptions(solve={'initialization':'explicit','tolerance':1e-10,'max_steps':3000}))
    frames=[]
    for distance in [1.35,1.45,1.55,1.65,1.4,1.6]:
        atoms=dimer()
        atoms.positions[1,0]=distance
        result=oracle(teacher,batch([atoms]),False)
        atoms.info['REF_energy']=float(result['energy'].detach()[0])
        atoms.info['REF_dipole']=result['dipole'].detach().numpy()[0]
        atoms.info['config_dipole_weight']=np.ones(3)
        atoms.arrays['REF_forces']=result['forces'].detach().numpy()
        atoms.arrays['REF_charges']=result['density_coefficients'].detach().numpy()
        frames.append(atoms)
    trainfile,validfile=tmp_path/'train.xyz',tmp_path/'valid.xyz'
    write(trainfile,frames[:4],format='extxyz'); write(validfile,frames[4:],format='extxyz')
    def stage(mode,start,end):
        return dict(name=mode,start=start,end=end,lr=.0001,loss={'energy_per_atom':1.,'forces':1.,'atomic_multipoles':.1,'dipole_per_atom':.1},cloud_training_options={'mode':mode,'diagnostics':'summary','solve':{'method':method if mode=='self_consistent' else 'pgd','initialization':'explicit','steps':3,'tolerance':1e-8,'max_steps':3000}})
    config=dict(name='cloud_integration',seed=5,device=os.environ.get('CLOUDNET_TEST_DEVICE','cpu'),default_dtype='float64',model='CloudMACE',hidden_irreps='4x0e+4x1o',num_interactions=2,num_radial_basis=4,max_ell=1,correlation=2,radial_MLP='[8]',MLP_irreps='4x0e',interaction_first='RealAgnosticInteractionBlock',r_max=4.,E0s='{1:0.,8:0.}',avg_num_neighbors=2.,compute_avg_num_neighbors=False,batch_size=2,valid_batch_size=2,eval_interval=1,optimizer='adam',error_table='EnergyDensityDipoleRMSE',compute_forces=True,compute_stress=False,compute_polarizability=False,ema=True,restart_latest=True,save_all_checkpoints=True,atomic_multipoles_max_l=0,atomic_multipoles_smearing_width=1.,train_file=str(trainfile),valid_file=str(validfile),test_file=str(validfile),log_on_test_sets=True,plot=False,cloud_options={'effective_nuclear_charges':{1:1,8:2},'head_width':8,'electron_self_interaction':True},heads={'DFT':{'info_keys':{'energy':'REF_energy','dipole':'REF_dipole','total_charge':'total_charge'},'arrays_keys':{'forces':'REF_forces','atomic_multipoles':'REF_charges'}}})
    config['train_schedule']={0:stage('unrolled',0,0),1:stage('self_consistent',1,1)}
    transition=tmp_path/'transition'
    run(config,transition)
    for mode in ['unrolled','self_consistent']:
        exported=transition/f'cloud_integration_{mode}.model'
        metadata=json.loads(exported.with_suffix('.cloud.json').read_text())
        assert metadata['cloud_training_options']['mode'] == mode
        model=torch.load(exported,weights_only=False,map_location='cpu')
        wrapper=CloudWrapper(None,{'forces':True},metadata['cloud_training_options'])
        result=wrapper(model,batch([frames[4]]),False)
        if mode=='unrolled': assert result['cloud_diagnostics'][0]['steps'] == 3
        else:
            assert result['cloud_diagnostics'][0]['residual'] <= 1e-8
            assert result['cloud_diagnostics'][0]['method'] == method
        predicted=tmp_path/f'{mode}_pred.xyz'
        subprocess.run([sys.executable,str(REPO/'scripts/eval_cloudnet.py'),'--model',str(exported),'--input',str(validfile),'--output',str(predicted)],check=True)
        loaded=read(predicted,index=0)
        assert loaded.info['cloud_energy'] == pytest.approx(float(result['energy'][0].detach()),abs=1e-10)
    for group in ['node_embedding.','interactions.','products.','readouts.','cloud_energy.']:
        first=state(transition,'unrolled')['model']; second=state(transition,'self_consistent')['model']
        assert any(not torch.equal(first[k],second[k]) for k in first if k.startswith(group) and isinstance(first[k],torch.Tensor)),group
    continuation_mode='self_consistent' if method=='ncg' else 'unrolled'
    config['train_schedule']={0:stage(continuation_mode,0,1)}
    uninterrupted=tmp_path/'uninterrupted'
    run(config,uninterrupted)
    config['train_schedule'][0]['end']=0
    resumed=tmp_path/'resumed'
    run(config,resumed)
    config['train_schedule'][0]['end']=1
    run(config,resumed)
    left,right=state(uninterrupted,continuation_mode),state(resumed,continuation_mode)
    for key,value in left['model'].items():
        if isinstance(value,torch.Tensor): torch.testing.assert_close(value,right['model'][key],atol=1e-12,rtol=1e-12)
        else: assert value == right['model'][key]
    assert left['progress'] == right['progress']
    for a,b in zip(left['ema']['shadow_params'],right['ema']['shadow_params']):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
