"""Independent capacity GGUF. Zero capacity omits optional prefetch tensors.
All remaining tensor bytes are checked completely, with no precision conversion.
"""
import argparse,struct
from common import *
sys.path.insert(0,str(REPOS['MoE-SpAc']/'gguf-py'))
from gguf import GGUFReader

def make(slots,out):
    assert slots==0 or 64<=slots<=256,'Native CUDA fallback encodes expert IDs 0..63; positive capacity must be >=64'
    out=Path(out);assert out.resolve()!=TARGET.resolve()
    info=out.with_suffix('.capacity.json')
    if info.exists():
        meta=json.loads(info.read_text());assert meta['slots']==slots and out.is_file();return
    out.parent.mkdir(parents=True,exist_ok=True)
    reader=GGUFReader(str(TARGET));cache=[t for t in reader.tensors if 'prefetch' in t.name]
    assert len(cache)==3 and all(int(t.shape[2])==256 for t in cache)
    tensors=[t for t in reader.tensors if slots or 'prefetch' not in t.name]
    with TARGET.open('rb') as f:original=f.read(reader.data_offset)
    header=bytearray(original[:min(t.field.offset for t in reader.tensors)])
    struct.pack_into('<Q',header,8,len(tensors))
    cursor=0;layout=[];changes=[]
    for t in tensors:
        parts=t.field.parts;descriptor=bytearray(original[t.field.offset:t.field.offset+sum(x.nbytes for x in parts)])
        is_cache='prefetch' in t.name;size=slots*(t.n_bytes//256) if is_cache else t.n_bytes
        if is_cache:struct.pack_into('<Q',descriptor,sum(x.nbytes for x in parts[:3])+16,slots)
        struct.pack_into('<Q',descriptor,sum(x.nbytes for x in parts[:-1]),cursor)
        header.extend(descriptor);layout.append((t,cursor,size))
        if is_cache:changes.append(dict(tensor=t.name,slots=slots,bytes=size))
        cursor+=(size+31)//32*32
    header.extend(b'\0'*((-len(header))%32));data_offset=len(header)
    tmp=out.with_suffix('.building')
    with tmp.open('wb') as f:
        f.write(header)
        for t,offset,size in layout:
            assert f.tell()==data_offset+offset
            data=memoryview(t.data).cast('B');left=size
            while left:
                n=min(left,len(data));f.write(data[:n]);left-=n
            f.write(b'\0'*((-size)%32))
    check=GGUFReader(str(tmp));old={t.name:t for t in reader.tensors};verified=[]
    for t in check.tensors:
        if 'prefetch' in t.name:assert int(t.shape[2])==slots
        else:
            o=old[t.name];assert t.n_bytes==o.n_bytes and (t.shape==o.shape).all() and t.tensor_type==o.tensor_type
            assert (t.data.view('u1')==o.data.view('u1')).all(),t.name
            verified.append(t.name)
    assert set(verified)=={t.name for t in reader.tensors if 'prefetch' not in t.name}
    tmp.replace(out)
    write(info,dict(slots=slots,ratio=slots/1664,cache_bytes=slots*EXPERT_BYTES,source=str(TARGET),changes=changes,packed_layout=True,zero_mode='optional prefetch tensors omitted' if not slots else None,verified_noncache_tensors=verified,source_sha256=file_hash(TARGET),output_sha256=file_hash(out),non_cache_tensors='all non-cache tensor bytes compared exactly after writing'))
    print('GGUF capacity',slots,'ready',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--slots',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args();make(a.slots,a.out)
