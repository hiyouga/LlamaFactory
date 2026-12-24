"""Synthetic CPU checks of reviewed BF16 codecs. Run offline in an isolated PyTorch 2.8 container."""
import ast,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parent
HASH={'I4-9':'e2ca0b5ea81f66041b39a70c379f896f2c7a5efd5e321b889b30d64d88c3ff28',
      'I4-8':'05c9b685ad2b93df24e44f78629985744668841700b6f7e0317416e8039f9984',
      'I4-5':'83c0658992d1fb8b9adbec7680573343e382bc178ac49dd325cc5593790dc12f',
      'I4-6':'b280b992010009da0c57a5ad26469060e0071f486ecfcb4c2d5f9889aa278ff6'}
def load(key):
    data=(ROOT/'engines'/(key+'.py')).read_bytes()
    if hashlib.sha256(data).hexdigest()!=HASH[key]:
        raise ValueError('different source')
    cls,=[n for n in ast.parse(data).body if isinstance(n,ast.ClassDef) and n.name=='Engine']
    keep={'_pack','_decode_hook' if key!='I4-6' else '_unpack_weight'}
    cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in keep]
    if {n.name for n in cls.body}!=keep:raise ValueError('missing method')
    scope={'torch':torch}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),key,'exec'),scope)
    return scope['Engine']()
def test(codec,key,bits):
    weight=bits.view(torch.bfloat16)
    destination=torch.empty(bits.numel()//2,dtype=torch.int32)
    if key=='I4-9':
        encoded,codes,bias=codec._pack(weight,131072)
        size=max(10*encoded.shape[-1],(3*codes.numel()+1)//2)
        codec.temp=torch.empty(size,dtype=torch.int32)
        codec.shifts=torch.tensor([5,4,3,2,1],dtype=torch.int32).view(5,1)
        decode=codec._decode_hook(encoded,destination,codes,bias,False)
        decode(None,None)
        corrections=codes.numel()
    elif key in ('I4-5','I4-8'):
        encoded,index,values=codec._pack(weight,131072)
        codec.temp=torch.empty(encoded.numel(),dtype=torch.int32)
        decode=codec._decode_hook(encoded,destination,index,values,False)
        decode(None,None)
        corrections=index.numel()
    else:
        payload,table,bad,patch=codec._pack(weight)
        codes=torch.empty_like(destination)
        codec.blocks={None:(-1,payload,table,bad,patch,destination,codes)}
        codec._unpack_weight(None,None)
        corrections=bad.numel()
    wrong=int((destination.view(torch.int16)!=bits.reshape(-1)).sum())
    if wrong:raise ValueError((key,wrong))
    return dict(values=bits.numel(),patch_entries=corrections,wrong=wrong)
def main():
    # Four permutations of every 16-bit pattern. Include both signs, denormals, infinities and NaN payloads.
    codes=torch.arange(65536,dtype=torch.int32)
    all_values=torch.stack([((codes*(2*j+1)+j*8191)&65535).to(torch.int16) for j in range(4)])
    if not all(row.unique().numel()==65536 for row in all_values):raise AssertionError()
    gen=torch.Generator().manual_seed(2468)
    common=(((codes[:32768]&0x7ff)|0x3800|((codes[:32768]&0x800)<<4)).to(torch.int16)).repeat(4)
    mixture=common.repeat(2)
    mixture[::41]=all_values.ravel()[::41]
    random=torch.randint(-32768,32768,(4,65536),generator=gen,dtype=torch.int16)
    data={'all_patterns':all_values,'common_only':common,'sparse_patches':mixture,'mixed_random':random}
    # Vary lane order, both halves of the integer words, and the bias of the exponent window.
    data['all_lanes']=torch.stack([((codes*(2*j+1)+j*257)&65535).to(torch.int16) for j in range(32)])
    for exponent in (0,120,248):
        vector=((codes & 1023)|(codes & 32768)|(exponent << 7)).to(torch.int16)
        vector[::31]=all_values[2,::31]
        data['biased_'+str(exponent)]=vector
    result={'official':0,'scope':'cpu_synthetic_integer_roundtrip','engines':{}}
    with torch.inference_mode():
        for key in HASH:
            codec=load(key)
            result['engines'][key]={k:test(codec,key,v) for k,v in data.items()}
    print(json.dumps(result))
if __name__=='__main__':main()
