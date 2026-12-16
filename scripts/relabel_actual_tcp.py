"""Create a new LeRobot dataset with future measured TCP labels; reuse immutable video files."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from actual_tcp_actions import relabel_action_array


def json_value(v):
    if isinstance(v,dict):return {k:json_value(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [json_value(x) for x in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v


def relabel(source, output, offset=1):
    from lerobot.datasets.compute_stats import get_feature_stats, aggregate_stats
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('Output exists; choose a new dataset directory')
    if source==output or source in output.parents:raise ValueError('Output must be outside the source dataset')
    info=json.loads((source/'meta/info.json').read_text())
    files=sorted((source/'data').rglob('*.parquet'))
    tables=[pq.read_table(p) for p in files]
    data=pa.concat_tables(tables)
    states=np.stack(data['observation.state'].to_pylist())
    actions=np.stack(data['action'].to_pylist())
    episode_ids=np.array(data['episode_index'])
    if not np.array_equal(np.array(data['index']),np.arange(len(actions))):
        raise ValueError('Expected data files in contiguous global-index order')
    meta_files=sorted((source/'meta/episodes').rglob('*.parquet'))
    meta_tables=[pq.read_table(p) for p in meta_files]
    episode_rows=[row for table in meta_tables for row in table.to_pylist()]
    numeric={k:v for k,v in info['features'].items() if v['dtype'] not in ('video','image','string','language')}
    arrays={k:np.asarray(data[k].to_pylist()).reshape(len(data),-1) for k in numeric}
    new=np.empty_like(actions)
    stats=[]
    filled=np.zeros(len(data),dtype=bool)
    summaries=[]
    for row in episode_rows:
        ep,start,end=int(row['episode_index']),int(row['dataset_from_index']),int(row['dataset_to_index'])
        if not 0<=start<end<=len(data) or filled[start:end].any() or not np.all(episode_ids[start:end]==ep):
            raise ValueError('Invalid episode boundary')
        if end-start!=int(row['length']) or not np.array_equal(arrays['frame_index'][start:end,0],np.arange(end-start)):
            raise ValueError('Noncontiguous episode frame indices')
        if not np.allclose(np.diff(arrays['timestamp'][start:end,0]),1/info['fps'],atol=1e-5,rtol=0):
            raise ValueError('Episode timestamps contain a gap or irregular grid')
        new[start:end]=relabel_action_array(states[start:end],actions[start:end],offset)
        filled[start:end]=True
        ep_stats={}
        for key,value in row.items():
            if key.startswith('stats/'):
                _,feature,metric=key.split('/',2)
                ep_stats.setdefault(feature,{})[metric]=np.asarray(value)
        for key in numeric:
            values=new[start:end] if key=='action' else arrays[key][start:end]
            computed=get_feature_stats(values,axis=0,keepdims=False)
            ep_stats[key]=computed
            for metric,value in computed.items():row[f'stats/{key}/{metric}']=json_value(value)
        stats.append(ep_stats)
        lead=np.linalg.norm(new[start:end,:3]-states[start:end,6:9],axis=1)*100
        summaries.append({'episode_index':ep,'frames':end-start,'tail_hold_frames':min(offset,end-start),
                          'max_lead_cm':float(lead.max())})
    if not filled.all():raise ValueError('Episode metadata does not cover all data frames')
    if not np.array_equal(new[:,9],actions[:,9]):raise AssertionError('Gripper commands shifted')
    arrays['action']=new
    lo,hi=np.array([-.6,-.6,-.01]),np.array([.6,.6,1.])
    outside=int(((new[:,:3]<lo)|(new[:,:3]>hi)).any(1).sum())
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.'+output.name+'.building-',dir=output.parent))
    linked=0
    try:
        shutil.copytree(source/'meta',stage/'meta',dirs_exist_ok=True)
        offset_row=0
        for path,table in zip(files,tables):
            n=len(table)
            field=table.schema.field('action')
            table=table.set_column(table.schema.get_field_index('action'),field,
                                  pa.array(new[offset_row:offset_row+n].tolist(),type=field.type))
            destination=stage/path.relative_to(source);destination.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(table,destination)
            offset_row+=n
        offset_row=0
        for path,table in zip(meta_files,meta_tables):
            destination=stage/path.relative_to(source)
            pq.write_table(pa.Table.from_pylist(episode_rows[offset_row:offset_row+len(table)],schema=table.schema),destination)
            offset_row+=len(table)
        (stage/'meta/stats.json').write_text(json.dumps(json_value(aggregate_stats(stats)),indent=2)+'\n')
        for path in (source/'videos').rglob('*'):
            if path.is_file():
                destination=stage/path.relative_to(source);destination.parent.mkdir(parents=True,exist_ok=True)
                os.link(path,destination)
                linked+=1
        if (source/'source_manifest.json').exists():shutil.copy2(source/'source_manifest.json',stage/'source_manifest.json')
        if (source/'gripper_feedback.jsonl').exists():shutil.copy2(source/'gripper_feedback.jsonl',stage/'gripper_feedback.jsonl')
        report={'source_dataset':str(source),'action_source':'actual_next','action_offset_frames':offset,
                'action_offset_s':offset/info['fps'],'fps':info['fps'],'frame':'base',
                'rotation6d':'R[:,0] followed by R[:,1]',
                'action_pose':'measured TCP at t+offset within the same episode',
                'gripper_alignment':'held command at t; not shifted',
                'tail':'repeat final measured TCP pose for unavailable future steps; retain command at t',
                'observations':'unchanged, no future images or state added',
                'video_storage':'hardlinks to unchanged source video files', 'video_files_linked':linked,
                'frames':len(data),'episodes':len(episode_rows),'action_xyz_min':new[:,:3].min(0).tolist(),
                'action_xyz_max':new[:,:3].max(0).tolist(),'outside_current_workspace':outside,
                'max_lead_cm':max(r['max_lead_cm'] for r in summaries),'episode_summaries':summaries,
                'state_schema':'ur3_tcp_gripper_v3' if states.shape[1]==16 else 'ur3_tcp_v2',
                'requires_new_policy':True}
        (stage/'relabel_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--action-offset-frames',type=int,default=1)
    args=p.parse_args()
    if args.action_offset_frames<1:p.error('action-offset-frames must be positive')
    result=relabel(args.source,args.root,args.action_offset_frames)
    print(json.dumps({k:v for k,v in result.items() if k!='episode_summaries'},indent=2))


if __name__=='__main__':main()
