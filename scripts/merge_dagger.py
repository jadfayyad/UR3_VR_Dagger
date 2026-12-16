"""Create a new training dataset from a fixed baseline plus exported human corrections."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from lerobot.datasets.aggregate import aggregate_datasets
from merge_gripper_v3 import numeric
from bag_dataset import require_output_space


def merge(args):
    if args.root.exists():raise ValueError('output exists; choose a new --root')
    baseline=json.loads((args.demonstrations/'merge_provenance.json').read_text())
    if not (baseline.get('validated') and baseline.get('state_schema')=='ur3_tcp_gripper_v3'
            and baseline.get('action_source')=='actual_next' and baseline.get('action_offset_frames')==1):
        raise ValueError('baseline must be a validated merged measured-TCP/gripper dataset')
    sources=[Path(s) for s in baseline['sources']];n=len(sources);v=len(baseline.get('validation_demos',[]))
    if not v or baseline.get('validation_episode_indices')!=list(range(n-v,n)):
        raise ValueError('baseline must have an explicit tail holdout; it will be preserved unchanged')
    corrections=[]
    for export in args.corrections:
        manifest=json.loads((export/'dagger_export.json').read_text())
        if not manifest.get('complete'):raise ValueError('incomplete correction export: '+str(export))
        for item in manifest['outputs']:
            root=Path(item['root'])
            if not root.is_absolute():root=export/root.name
            if root.resolve() in {p.resolve() for p in sources+corrections}:
                raise ValueError('duplicate correction source: '+str(root))
            corrections.append(root)
    if not corrections:raise ValueError('no correction episodes')
    ordered=sources[:-v]+corrections+sources[-v:];signature=None;tasks=set()
    for root in ordered:
        p=json.loads((root/'capture_provenance.json').read_text());info=json.loads((root/'meta/info.json').read_text())
        if not (p.get('action_source')=='actual_next' and p.get('action_offset_frames')==1
                and p.get('state_schema')=='ur3_tcp_gripper_v3' and not p.get('include_command_rejections')
                and not p['quality']['invalid_after_start'] and info['fps']==30 and info['total_episodes']==1):
            raise ValueError('incompatible source: '+str(root))
        if root in corrections and p.get('collection_mode')!='dagger_correction':
            raise ValueError('correction is not an expert-only export: '+str(root))
        current={k:(f['dtype'],f['shape'],f.get('names')) for k,f in info['features'].items()}
        if signature is None:signature=current
        if current!=signature:raise ValueError('feature schema differs: '+str(root))
        df=numeric(root);s=np.stack(df['observation.state']);act=np.stack(df.action)
        if s.shape[1]!=16 or act.shape[1]!=10 or not np.isfinite(s).all() or not np.isfinite(act).all():
            raise ValueError('invalid numeric state/action: '+str(root))
        np.testing.assert_allclose(act[:-1,:9],s[1:,6:15],atol=1e-6)
        tasks.update(pd.read_parquet(root/'meta/tasks.parquet').index)
    if len(tasks)!=1:raise ValueError('explicit tail holdout requires a single task')
    require_output_space(args.root)
    aggregate_datasets(repo_ids=['local/ur3-demo']*len(ordered),roots=ordered,
        aggr_repo_id='local/ur3-actual-gripper-v3',aggr_root=args.root,
        concatenate_videos=False,concatenate_data=False)
    merged=numeric(args.root).sort_values('index');expected=pd.concat([numeric(p) for p in ordered],ignore_index=True)
    for key in ['observation.state','action']:
        np.testing.assert_array_equal(np.stack(merged[key]),np.stack(expected[key]))
    count=len(ordered);train_names=baseline['train_demos']+['correction:'+str(p.resolve()) for p in corrections]
    provenance={'validated':True,'state_schema':'ur3_tcp_gripper_v3','action_source':'actual_next',
                'action_offset_frames':1,'total_episodes':count,'total_frames':len(merged),
                'sources':[str(p.resolve()) for p in ordered],'train_demos':train_names,
                'validation_demos':baseline['validation_demos'],'train_episode_indices':list(range(count-v)),
                'validation_episode_indices':list(range(count-v,count)),
                'baseline':str(args.demonstrations.resolve()),'correction_exports':[str(p.resolve()) for p in args.corrections],
                'selection':'all baseline training episodes + expert correction windows; original holdout unchanged'}
    (args.root/'merge_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    with (args.root/'gripper_feedback.jsonl').open('w') as output:
        for episode,root in enumerate(ordered):
            for line in (root/'gripper_feedback.jsonl').read_text().splitlines():
                row=json.loads(line);row['episode_index']=episode;output.write(json.dumps(row)+'\n')
    print(json.dumps(provenance,indent=2));return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demonstrations',type=Path,required=True)
    p.add_argument('--corrections',type=Path,nargs='+',required=True);p.add_argument('--root',type=Path,required=True)
    merge(p.parse_args())

if __name__=='__main__':main()
