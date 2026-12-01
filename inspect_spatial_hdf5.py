import hashlib,json,os
from pathlib import Path
import h5py
base=Path(os.environ['TEMP'])/'libero_spatial_action_consequence_20261116_download'
rows=[]
for p in sorted(base.glob('*.hdf5')):
    with h5py.File(p,'r') as h:
        data=h['data']
        demos=sorted(data.keys())
        demo_info=[]
        for demo in demos:
            g=data[demo]
            state=g['states']; actions=g['actions']
            xml=g.attrs.get('model_file','')
            if isinstance(xml,bytes): xml=xml.decode()
            initial=state[0]
            demo_info.append({'demo':demo,'state_shape':list(state.shape),'state_dtype':str(state.dtype),'actions_shape':list(actions.shape),'actions_dtype':str(actions.dtype),'xml_sha256':hashlib.sha256(xml.encode()).hexdigest(),'initial_state_sha256':hashlib.sha256(initial.tobytes()).hexdigest(),'model_file_bytes':len(xml)})
        rows.append({'path':str(p),'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'demo_count':len(demos),'demos':demo_info})
out=Path(r'outputs/libero_spatial_action_consequence_20261116/manifests/source_hdf5_structure.json')
out.write_text(json.dumps({'schema_version':1,'source':'official yifengzhu-hf/LIBERO-datasets via hf-mirror.com','files':rows},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'files':len(rows),'bytes':sum(x['bytes'] for x in rows),'demo_counts':{x['name']:x['demo_count'] for x in rows}},ensure_ascii=False,indent=2))
