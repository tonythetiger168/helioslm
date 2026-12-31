from dataclasses import asdict
import hashlib
import shutil
import torch
try:
    import pytest
except ImportError:
    # v5.301: also executed directly by the daily gate (no pytest installed).
    from helioslm_v5.tests._pytest_shim import pytest
from examples.native_05b import NativeConfig,NativeLM,RMSNorm,rotary


@pytest.fixture(autouse=True)
def single_thread():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny(): return NativeConfig(vocab_size=41,hidden_size=32,intermediate_size=64,num_layers=2,num_heads=4,max_context=16,num_kv_heads=2)


def exact(a,b):
    if isinstance(a,torch.Tensor): assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: exact(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b)
        for x,y in zip(a,b): exact(x,y)
    else: assert a==b


def test_actual_full_architecture_meta_count():
    with torch.device('meta'): model=NativeLM()
    assert sum(p.numel() for p in model.parameters())==496051200==model.config.parameter_count()
    assert model.config.num_kv_heads == 4
    assert model.config.max_context == 32768
    assert model.config.rope_theta == 1000000.0
    assert model.layers[0].k.weight.shape == model.layers[0].v.weight.shape == (256, 1024)
    assert model.output.weight is model.embedding.weight
    assert all(p.is_meta for p in model.parameters())


def test_rms_and_rotary_reference():
    x=torch.tensor([[[[1.,2.,3.,4.],[2.,3.,4.,5.]]]])
    norm=RMSNorm(4,1e-6)
    torch.testing.assert_close(norm(x),x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt())
    rotated=rotary(x,10000.)
    torch.testing.assert_close(rotated[:,:,0],x[:,:,0])
    torch.testing.assert_close(rotated.square().sum(-1),x.square().sum(-1))
    # Position1, first pair: conventional angle1 rotation.
    angle=torch.tensor(1.)
    torch.testing.assert_close(rotated[0,0,1,0],2*angle.cos()-3*angle.sin())


def test_causal_prefix_and_training_gradients():
    torch.manual_seed(31);m=NativeLM(tiny())
    ids=torch.randint(0,41,(2,10));other=ids.clone();other[:,6:]=(other[:,6:]+1)%41
    torch.testing.assert_close(m(ids)[:,:6],m(other)[:,:6],rtol=0,atol=0)
    loss=m.loss(ids);loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert sum(p.numel() for p in m.parameters())==tiny().parameter_count()


def test_gqa_matches_expanded_mha_reference():
    from dataclasses import replace

    torch.manual_seed(41)
    grouped = NativeLM(tiny()).eval()
    reference = NativeLM(replace(grouped.config, num_kv_heads=4)).eval()
    state = grouped.state_dict()
    for key, weight in state.items():
        if key.endswith((".k.weight", ".v.weight")):
            width = weight.shape[1]
            state[key] = weight.reshape(2, -1, width).repeat_interleave(2, dim=0).reshape(-1, width)
    reference.load_state_dict(state)
    ids = torch.randint(0, grouped.config.vocab_size, (2, 12))
    with torch.inference_mode():
        torch.testing.assert_close(grouped(ids), reference(ids))


def test_random_init_cpu_new_directory_resume_exact(tmp_path):
    torch.manual_seed(20261106);c=tiny();model=NativeLM(c);opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    def step(m,o):
        ids=torch.randint(0,c.vocab_size,(2,12));o.zero_grad(set_to_none=True)
        loss=m.loss(ids);loss.backward();o.step();return loss.detach()
    step(model,opt)
    original=tmp_path/'original';original.mkdir();file=original/'state.pt'
    torch.save({'config':asdict(c),'model':model.state_dict(),'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':1,'tokens':22},file)
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    expected_loss=step(model,opt);expected_rng=torch.get_rng_state().clone()
    restored=tmp_path/'new-directory';shutil.copytree(original,restored)
    assert hashlib.sha256((restored/'state.pt').read_bytes()).hexdigest()==digest
    state=torch.load(restored/'state.pt',weights_only=True)
    resumed=NativeLM(NativeConfig(**state['config']));resumed.load_state_dict(state['model'])
    resumed_opt=torch.optim.AdamW(resumed.parameters(),lr=1e-3);resumed_opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng']);actual_loss=step(resumed,resumed_opt)
    exact(expected_loss,actual_loss);exact(model.state_dict(),resumed.state_dict())
    exact(opt.state_dict(),resumed_opt.state_dict());exact(expected_rng,torch.get_rng_state())
    assert state['tokens']+22==44 and state['step']+1==2
    assert resumed.output.weight is resumed.embedding.weight


@pytest.mark.parametrize('kw',[{'hidden_size':31},{'num_heads':0},{'num_kv_heads':0},{'num_kv_heads':3},{'max_context':0},{'rope_theta':float('nan')}])
def test_invalid_config(kw):
    with pytest.raises(ValueError): NativeConfig(**kw)


def test_rotary_at_last_default_context_position():
    config = NativeConfig()
    x = torch.zeros((1, 1, config.max_context, 4))
    x[..., 0] = 1
    x[..., 2] = 1
    rotated = rotary(x, config.rope_theta)
    position = torch.tensor(config.max_context - 1, dtype=torch.float32)
    angles = position * torch.tensor([1.0, config.rope_theta ** -0.5])
    expected = torch.stack((angles.cos(), angles.sin()), dim=-1).flatten()
    torch.testing.assert_close(rotated[0, 0, -1], expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gqa_prefix_across_context_lengths(dtype):
    torch.manual_seed(41)
    config = NativeConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                          num_layers=2, num_heads=8, num_kv_heads=2, max_context=256)
    model = NativeLM(config).eval().to(dtype)
    ids = torch.randint(config.vocab_size, (1, config.max_context))
    with torch.inference_mode():
        short = model(ids[:, :32])
        long_prefix = model(ids)[:, :32]
    atol, rtol = (1e-6, 1e-5) if dtype == torch.float32 else (1e-3, 1e-2)
    torch.testing.assert_close(short, long_prefix, atol=atol, rtol=rtol)


def test_context_and_input_contract():
    m=NativeLM(tiny())
    for ids in (torch.zeros((1,17),dtype=torch.long),torch.zeros((1,0),dtype=torch.long),torch.zeros((1,3))):
        with pytest.raises(ValueError): m(ids)
    with pytest.raises(ValueError): m.loss(torch.ones((1,1),dtype=torch.long))
