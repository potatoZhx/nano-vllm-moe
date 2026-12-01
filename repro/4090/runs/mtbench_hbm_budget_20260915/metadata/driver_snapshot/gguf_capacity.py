"""Change only cache tensor shape/data in a separate GGUF; target tensors are copied byte-for-byte."""
import argparse,os,struct,subprocess,sys
from common import *
sys.path.insert(0,str(HOME/'MoE-SpAc/gguf-py'))
from gguf import GGUFReader

def make(slots,out):
    assert 1<=slots<=6144
    source=Path('/data1/models/Qwen3-30B-A3B-gguf.gguf')
    out=Path(out)
    assert out.resolve()!=source.resolve()
    info=out.with_suffix('.capacity.json')
    if info.exists() and json.loads(info.read_text()).get('packed_layout') and json.loads(info.read_text())['slots']==slots:
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    reader=GGUFReader(str(source))
    cache=[t for t in reader.tensors if 'prefetch' in t.name]
    assert len(cache)==3 and all(int(t.shape[2])==1024 for t in cache)
    with source.open('rb') as f:header=bytearray(f.read(reader.data_offset))
    cursor=0;changes=[];layout=[]
    for t in reader.tensors:
        parts=t.field.parts
        dims_pos=t.field.offset+sum(x.nbytes for x in parts[:3])
        offset_pos=t.field.offset+sum(x.nbytes for x in parts[:-1])
        is_cache='prefetch' in t.name
        size=slots*(t.n_bytes//1024) if is_cache else t.n_bytes
        if is_cache:struct.pack_into('<Q',header,dims_pos+16,slots)
        struct.pack_into('<Q',header,offset_pos,cursor)
        layout.append((t,cursor,size))
        if is_cache:changes.append(dict(tensor=t.name,slots=slots,bytes=size,data_offset=reader.data_offset+cursor))
        cursor+=(size+31)//32*32
    tmp=out.with_suffix('.building')
    with tmp.open('wb') as f:
        f.write(header)
        for t,offset,size in layout:
            assert f.tell()==reader.data_offset+offset
            data=memoryview(t.data).cast('B');left=size
            while left:
                n=min(left,len(data));f.write(data[:n]);left-=n
            padding=(-size)%32
            if padding:f.write(b'\0'*padding)
    check=GGUFReader(str(tmp));old={t.name:t for t in reader.tensors}
    for t in check.tensors:
        if 'prefetch' in t.name:assert int(t.shape[2])==slots
        else:
            o=old[t.name];assert t.n_bytes==o.n_bytes and (t.shape==o.shape).all()
            # Check the complete tensor bytes, not only a sample.
            assert (t.data.view('u1')==o.data.view('u1')).all(),t.name
    tmp.replace(out)
    write(info,dict(slots=slots,ratio=slots/6144,cache_bytes=slots*9437184,source=str(source),changes=changes,packed_layout=True,
                    non_cache_tensors='copied without conversion; all non-cache tensor bytes compared exactly after writing'))
    print('GGUF capacity',slots,'ready',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--slots',type=int,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();make(a.slots,a.out)
